# FoodieBot – RAG chatbot for Hotel Food and Prebooking

FoodieBot answers customer questions about restaurants, dishes, prices, stock,
ratings, table booking and ordering. Logged-in customers can also ask about
their own bookings, orders and cart.

It is built the same way as the separate `rag_chatbot` project
(LangChain + HuggingFace `all-MiniLM-L6-v2` embeddings + FAISS + Gemini 2.5 Flash),
moved inside Django.

## Setup
```bash
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # then add your GOOGLE_API_KEY
python manage.py build_rag_index   # first run downloads the embedding model (~90 MB)
python manage.py runserver
```
The chat button (💬) appears at the bottom-right of the home page and every customer page.

## Where the chatbot's knowledge comes from
| Source | What | How it updates |
|---|---|---|
| `rag_data/` folder | `help_guide.md` (how to use the site) plus any PDF, DOCX, TXT or MD you add | Automatically when files change |
| Database | Approved restaurants (name, place, address, phone, menu) and their menu items | Automatically when restaurants or menus change (checked every 30 seconds) |
| Live, at question time | Stock left, average ratings, latest reviews for the dishes/restaurants found | Always current, no rebuild |
| Live, logged-in customer only | That customer's own bookings, orders and cart | Always current, never stored in the shared index |

Pending or rejected restaurants are never shown.

## Files
```
prebookingapp/rag/
    config.py      settings, embedding model
    ingestion.py   load files + database, split, embed, save FAISS index
    retrieval.py   load index (auto-rebuild when data changes), find top 4 chunks
    live_data.py   stock, ratings, reviews, the user's own bookings/orders/cart
    llm.py         Gemini model and prompt
    chatbot.py     ask_question(): retrieve -> live data -> answer -> sources
prebookingapp/chatbot_views.py            /chatbot/ask/ and /chatbot/clear/
prebookingapp/templates/chatbot/widget.html   the chat window
prebookingapp/management/commands/build_rag_index.py
rag_data/help_guide.md
```

## Behaviour
- Answers only from the website's information; says so when it doesn't know.
- Remembers the last few messages, so follow-ups like "how much is it?" work.
- Without a `GOOGLE_API_KEY`, or if Gemini fails, it still replies with the most relevant information it found.
- Each browser session can ask up to 10 questions per minute (protects your API key).
- Login now stores the role (`user`, `restaurant`, `admin`, `worker`) in the session so the chatbot knows who is asking; logout clears the whole session.

## Tests
`python manage.py test prebookingapp` (18 tests; they use a stand-in embedding and a fake Gemini reply, so no internet is needed).
