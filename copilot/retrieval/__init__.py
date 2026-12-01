"""Retrieval: finding the passages that answer a question.

Its own package rather than part of ingest/, because ingestion and
retrieval are separate concerns that happen at different times -- one
writes chunks when a file arrives, the other reads them when a question is
asked. They share only the embedding model.
"""
