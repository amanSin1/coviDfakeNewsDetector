# fake-news-detector/django-backend/api/models.py

from django.db import models
from django.contrib.auth.models import User

class NewsAnalysis(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='analyses')
    text = models.TextField()
    prediction = models.CharField(max_length=10) # 'fake' or 'real'
    confidence = models.FloatField() # A value between 0 and 1
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at'] # Order by newest first

    def __str__(self):
        return f"Analysis by {self.user.username} - {self.prediction} ({self.confidence:.2f})"