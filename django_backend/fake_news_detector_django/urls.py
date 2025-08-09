# fake-news-detector/django-backend/fake_news_detector_django/urls.py

from django.contrib import admin
from django.urls import path, include
from api import views # <--- ADD THIS IMPORT to access index_page_view directly

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.index_page_view, name='index_page'), # <--- ADD THIS LINE FIRST
    path('api/', include('api.urls')),
]