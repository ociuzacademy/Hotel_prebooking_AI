"""Tests for the RAG chatbot.

The real embedding model and Gemini need internet access, so these tests
use a small word-based embedding and a fake Gemini reply instead.
Run with:  python manage.py test prebookingapp
"""
import hashlib
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from unittest import mock

from django.test import Client, TestCase, override_settings
from langchain_core.embeddings import Embeddings

from .models import tb_cart, tbl_booking, tbl_menu, tbl_register, tbl_restaurant
from .rag import chatbot, ingestion, llm, retrieval


class WordEmbeddings(Embeddings):
    """Tiny stand-in for the MiniLM model: hashed bag of words."""
    size = 256

    def _vec(self, text):
        v = [0.0] * self.size
        for w in re.findall(r'[a-z0-9]+', text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.size] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


HELP_GUIDE = Path(__file__).resolve().parent.parent / 'rag_data' / 'help_guide.md'


class RagTestCase(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / 'data').mkdir()
        shutil.copy(HELP_GUIDE, self.tmp / 'data' / 'help_guide.md')
        self.settings_override = override_settings(
            RAG_DATA_DIR=self.tmp / 'data',
            RAG_VECTORSTORE_DIR=self.tmp / 'index',
            GOOGLE_API_KEY='',
        )
        self.settings_override.enable()
        self.emb = mock.patch('prebookingapp.rag.config.get_embeddings', return_value=WordEmbeddings())
        self.emb.start()
        retrieval.reset_cache()
        retrieval._last_stale_check = 0.0

        self.rest = tbl_restaurant.objects.create(
            name='ABC REST', email='abc@x.com', pswd='123', adrs='XYZ street', plc='Thrissur',
            phn='9876543210', status='approved')
        self.pending_rest = tbl_restaurant.objects.create(
            name='Hidden Diner', email='h@x.com', pswd='123', adrs='Somewhere', plc='Kochi',
            phn='9000000000', status='pending')
        self.biryani = tbl_menu.objects.create(restaurant_id=self.rest, foodcategory='Biryani',
                                               description='tasty chicken biryani', price='230', qnty='10')
        tbl_menu.objects.create(restaurant_id=self.rest, foodcategory='Pizza',
                                description='Paneer Tikka Pizza', price='250', qnty='0')
        tbl_menu.objects.create(restaurant_id=self.pending_rest, foodcategory='Secret Soup',
                                description='not public yet', price='99', qnty='5')

        self.user = tbl_register.objects.create(name='Asha', email='asha@x.com', pswd='pw1', utype='user', plc='Thrissur')
        self.other = tbl_register.objects.create(name='Bob', email='bob@x.com', pswd='pw2', utype='user')

    def tearDown(self):
        self.emb.stop()
        self.settings_override.disable()
        retrieval.reset_cache()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def all_index_text(self):
        store = retrieval.load_vectorstore()
        return '\n'.join(d.page_content for d in store.docstore._dict.values())


class IngestionTests(RagTestCase):
    def test_index_has_help_guide_and_only_approved_restaurants(self):
        summary = ingestion.create_vectorstore()
        self.assertGreater(summary['chunks'], 3)
        text = self.all_index_text()
        self.assertIn('Booking a table', text)
        self.assertIn('ABC REST', text)
        self.assertIn('Biryani', text)
        self.assertNotIn('Hidden Diner', text)
        self.assertNotIn('Secret Soup', text)

    def test_stale_after_menu_change_even_with_queryset_update(self):
        ingestion.create_vectorstore()
        self.assertFalse(ingestion.index_is_stale())
        # The project edits menus with .update(), which does not fire signals.
        tbl_menu.objects.filter(id=self.biryani.id).update(price='260')
        self.assertTrue(ingestion.index_is_stale())

    def test_stock_change_does_not_force_rebuild(self):
        ingestion.create_vectorstore()
        tbl_menu.objects.filter(id=self.biryani.id).update(qnty='3')
        self.assertFalse(ingestion.index_is_stale())

    def test_auto_rebuild_on_question(self):
        ingestion.create_vectorstore()
        tbl_menu.objects.create(restaurant_id=self.rest, foodcategory='Dosa',
                                description='crispy masala dosa', price='90', qnty='8')
        retrieval._last_stale_check = 0.0
        docs = retrieval.retrieve_documents('masala dosa')
        self.assertTrue(any('Dosa' in d.page_content for d in docs))


class ChatbotTests(RagTestCase):
    def setUp(self):
        super().setUp()
        ingestion.create_vectorstore()

    def test_retrieves_right_dish_and_live_stock(self):
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='Yes!') as gen:
            answer, sources = chatbot.ask_question('Do you have chicken biryani?')
        self.assertEqual(answer, 'Yes!')
        kwargs = gen.call_args.kwargs
        context = gen.call_args.args[1]
        self.assertIn('Biryani', context)
        self.assertIn('10 portion(s) left', kwargs['live'])
        self.assertTrue(any('Biryani' in s for s in sources))

    def test_sold_out_shown_live(self):
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='ok') as gen:
            chatbot.ask_question('Paneer Tikka Pizza price')
        self.assertIn('currently sold out', gen.call_args.kwargs['live'])

    def test_user_sees_only_own_bookings(self):
        tbl_booking.objects.create(user_id=self.user, restaurant_id=self.rest, date='2026-12-20', time='19:00',
                                   total_guest='4', status='confirmed', booking_status='pending')
        tbl_booking.objects.create(user_id=self.other, restaurant_id=self.rest, date='2026-12-21', time='20:00',
                                   total_guest='9', status='pending', booking_status='pending')
        tb_cart.objects.create(user_id=self.user, menu_id=self.biryani, qnty='2', total_price='460', status='pending')
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='ok') as gen:
            _, sources = chatbot.ask_question('Is my booking confirmed?', user_id=self.user.id)
        account = gen.call_args.kwargs['account']
        self.assertIn('confirmed by the restaurant', account)
        self.assertIn('Biryani x2', account)
        self.assertNotIn('9 guest', account)
        self.assertIn('Your account', sources)

    def test_follow_up_uses_previous_question_for_search(self):
        history = [{'role': 'user', 'text': 'Tell me about the biryani'}, {'role': 'bot', 'text': 'It is tasty.'}]
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='Rs. 230') as gen:
            chatbot.ask_question('how much is it?', history=history)
        self.assertIn('Biryani', gen.call_args.args[1])
        self.assertIn('Tell me about the biryani', gen.call_args.kwargs['history'])

    def test_new_topic_is_not_mixed_with_previous_question(self):
        history = [{'role': 'user', 'text': 'Is my booking confirmed?'}, {'role': 'bot', 'text': 'Yes.'}]
        with mock.patch('prebookingapp.rag.chatbot.retrieve_documents', return_value=[]) as ret, \
                mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='ok'):
            chatbot.ask_question('Do you have biryani?', history=history)
        self.assertEqual(ret.call_args.args[0], 'Do you have biryani?')

    def test_fallback_shows_own_booking(self):
        tbl_booking.objects.create(user_id=self.user, restaurant_id=self.rest, date='2026-12-20', time='19:00',
                                   total_guest='4', status='confirmed', booking_status='pending')
        answer, _ = chatbot.ask_question('Is my booking confirmed?', user_id=self.user.id)
        self.assertIn('confirmed by the restaurant', answer)
        self.assertNotIn('**', answer)

    def test_fallback_without_api_key(self):
        answer, _ = chatbot.ask_question('How do I book a table?')
        self.assertIn('not available right now', answer)
        self.assertIn('book', answer.lower())

    @override_settings(GOOGLE_API_KEY='test-key')
    def test_prompt_sent_to_gemini(self):
        fake_llm = mock.Mock()
        fake_llm.invoke.return_value = mock.Mock(content=[{'type': 'text', 'text': 'Biryani costs Rs. 230.'}])
        with mock.patch('prebookingapp.rag.llm.get_llm', return_value=fake_llm):
            answer, _ = chatbot.ask_question('price of biryani')
        self.assertEqual(answer, 'Biryani costs Rs. 230.')
        prompt_text = fake_llm.invoke.call_args.args[0].to_string()
        self.assertIn('ONLY the information below', prompt_text)
        self.assertIn('tasty chicken biryani', prompt_text)

    @override_settings(GOOGLE_API_KEY='test-key')
    def test_gemini_error_falls_back(self):
        fake_llm = mock.Mock()
        fake_llm.invoke.side_effect = RuntimeError('quota exceeded')
        with mock.patch('prebookingapp.rag.llm.get_llm', return_value=fake_llm):
            answer, _ = chatbot.ask_question('price of biryani')
        self.assertIn('not available right now', answer)


class ChatbotViewTests(RagTestCase):
    def setUp(self):
        super().setUp()
        ingestion.create_vectorstore()

    def post(self, client, question):
        return client.post('/chatbot/ask/', data=json.dumps({'question': question}), content_type='application/json')

    def test_widget_on_home_page_and_answer_endpoint(self):
        r = self.client.get('/')
        self.assertContains(r, 'FoodieBot')
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='We have Biryani.'):
            r = self.post(self.client, 'biryani?')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['answer'], 'We have Biryani.')
        self.assertEqual(len(self.client.session['chat_history']), 2)

    def test_login_sets_role_and_personal_context_only_for_users(self):
        self.client.post('/login/', {'email': 'asha@x.com', 'pswd': 'pw1'})
        self.assertEqual(self.client.session['role'], 'user')
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='ok') as gen:
            self.post(self.client, 'my bookings')
        self.assertIn('Asha', gen.call_args.kwargs['account'])

        rest_client = Client()
        rest_client.post('/login/', {'email': 'abc@x.com', 'pswd': '123'})
        self.assertEqual(rest_client.session['role'], 'restaurant')
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='ok') as gen:
            self.post(rest_client, 'my bookings')
        self.assertEqual(gen.call_args.kwargs['account'], '')

    def test_logout_clears_session(self):
        self.client.post('/login/', {'email': 'asha@x.com', 'pswd': 'pw1'})
        self.client.get('/logout/')
        self.assertNotIn('role', self.client.session)

    def test_validation_rate_limit_and_csrf(self):
        self.assertEqual(self.post(self.client, '   ').status_code, 400)
        self.assertEqual(self.post(self.client, 'x' * 600).status_code, 400)
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='ok'):
            codes = [self.post(self.client, f'question {i}').status_code for i in range(11)]
        self.assertEqual(codes[:10], [200] * 10)
        self.assertEqual(codes[10], 429)
        strict = Client(enforce_csrf_checks=True)
        self.assertEqual(self.post(strict, 'hello').status_code, 403)

    def test_clear_history(self):
        with mock.patch('prebookingapp.rag.chatbot.generate_answer', return_value='ok'):
            self.post(self.client, 'hello')
        self.client.post('/chatbot/clear/')
        self.assertNotIn('chat_history', self.client.session)
