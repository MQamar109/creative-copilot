from django.urls import include, path

from copilot import views

urlpatterns = [
    path("api/", include("copilot.urls")),
    # The page last, so it can never shadow an API route. Static assets are
    # handled by whitenoise middleware before routing happens at all.
    path("", views.index, name="index"),
]
