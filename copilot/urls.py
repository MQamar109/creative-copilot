"""API routes.

Mounted under /api/ by config/urls.py.
"""

from django.urls import path

from copilot import views

urlpatterns = [
    path("health", views.health, name="health"),
]
