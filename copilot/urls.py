"""API routes.

Mounted under /api/ by config/urls.py.
"""

from django.urls import path

from copilot import views

urlpatterns = [
    path("health", views.health, name="health"),

    path("conversations", views.conversations, name="conversations"),
    path("conversations/<uuid:pk>", views.conversation_detail,
         name="conversation-detail"),
    path("conversations/<uuid:pk>/messages", views.messages, name="messages"),

    path("documents", views.documents, name="documents"),
    path("documents/<uuid:pk>", views.document_detail, name="document-detail"),

    path("search", views.search, name="search"),
]
