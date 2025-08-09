# fake-news-detector/django-backend/api/urls.py

from django.urls import path
from . import views

urlpatterns = [
    # Auth Endpoints
    path('auth/register', views.register_view, name='register'),
    path('auth/login', views.login_view, name='login'),
    path('auth/logout', views.logout_view, name='logout'),
    path('auth/me', views.me_view, name='me'),

    # News Analysis Endpoints
    path('news/analyze', views.analyze_news_view, name='analyze_news'),
    path('news/history', views.news_history_view, name='news_history'),

    # System Health Check
    path('news/health', views.health_check_view, name='health_check'),
]