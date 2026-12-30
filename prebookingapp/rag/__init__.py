"""RAG chatbot for the Hotel Food and Prebooking website.

Built the same way as the separate rag_chatbot project:
  ingestion.py  -> load documents + database, split, embed, save FAISS index
  retrieval.py  -> load the index and find relevant chunks
  llm.py        -> Gemini model and prompt
  chatbot.py    -> ask_question(): retrieve, add live data, answer, sources
plus live_data.py for stock/ratings and the user's own bookings and orders.
"""
