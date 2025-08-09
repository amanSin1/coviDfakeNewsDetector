# fake-news-detector/django-backend/api/views.py

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate, login, logout
# REMOVE: from django.contrib.auth.decorators import login_required # We won't use this specific decorator directly for API
from django.conf import settings
import json
import requests
from .models import NewsAnalysis
from django.db import IntegrityError
from django.contrib.auth.models import User # Make sure User is imported
from django.shortcuts import render

def index_page_view(request):
    """
    Renders the main index.html file.
    This will be served from the Django backend itself.
    """
    return render(request, 'api/index.html')
# --- Utility Functions ---
def get_user_data(user):
    """Helper to return user data for authenticated responses."""
    if user.is_authenticated:
        return {
            'id': user.id,
            'username': user.username,
            'email': user.email,
        }
    return None

def success_response(message, data=None, status=200):
    """Standard success JSON response."""
    response_data = {'success': True, 'message': message}
    if data is not None:
        response_data.update(data)
    return JsonResponse(response_data, status=status)

def error_response(message, status=400):
    """Standard error JSON response."""
    return JsonResponse({'success': False, 'error': message}, status=status)

# --- Authentication Views ---

@csrf_exempt
def register_view(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            username = data.get('username')
            password = data.get('password')
            email = data.get('email')

            if not username or not password or not email:
                return error_response('Username, password, and email are required.', status=400)

            try:
                user = User.objects.create_user(username=username, email=email, password=password)
                login(request, user) # Log the user in immediately after registration
                return success_response('Registration successful. You are now logged in.', {'user': get_user_data(user)}, status=201)
            except IntegrityError:
                return error_response('Username or email already exists.', status=409)
            except Exception as e:
                return error_response(f'Registration failed: {str(e)}', status=500)

        except json.JSONDecodeError:
            return error_response('Invalid JSON.', status=400)
    return error_response('Only POST requests are allowed for registration.', status=405)

@csrf_exempt
def login_view(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            username = data.get('username')
            password = data.get('password')

            if not username or not password:
                return error_response('Username and password are required.', status=400)

            user = authenticate(request, username=username, password=password)
            if user is not None:
                login(request, user)
                return success_response('Login successful.', {'user': get_user_data(user)})
            else:
                return error_response('Invalid username or password.', status=401)
        except json.JSONDecodeError:
            return error_response('Invalid JSON.', status=400)
    return error_response('Only POST requests are allowed for login.', status=405)

@csrf_exempt
def logout_view(request):
    if request.method == 'POST':
        logout(request)
        return success_response('Logout successful.')
    return error_response('Only POST requests are allowed for logout.', status=405)

def me_view(request):
    if request.user.is_authenticated:
        return success_response('User authenticated.', {'authenticated': True, 'user': get_user_data(request.user)})
    else:
        return success_response('User not authenticated.', {'authenticated': False})

# --- News Analysis Views ---

@csrf_exempt
# REMOVE: @login_required(raise_exception=True)
def analyze_news_view(request):
    if request.method == 'POST':
        # Manual authentication check for API
        if not request.user.is_authenticated:
            return error_response('Authentication required.', status=401)

        try:
            data = json.loads(request.body)
            article_text = data.get('text')

            if not article_text or len(article_text) < 10:
                return error_response('Article text must be at least 10 characters long.', status=400)

            # Call ML Service
            ml_service_url = settings.ML_SERVICE_URL
            try:
                ml_response = requests.post(ml_service_url, json={'text': article_text})
                ml_response.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
                ml_data = ml_response.json()

                if ml_data.get('success'):
                    prediction = ml_data['prediction']
                    confidence = ml_data['confidence']

                    # Save analysis to history
                    analysis = NewsAnalysis.objects.create(
                        user=request.user,
                        text=article_text,
                        prediction=prediction,
                        confidence=confidence
                    )
                    return success_response('Analysis complete.', {'result': {
                        'prediction': analysis.prediction,
                        'confidence': analysis.confidence,
                        'id': analysis.id
                    }})
                else:
                    return error_response(ml_data.get('error', 'ML service returned an error.'), status=ml_response.status_code)

            except requests.exceptions.ConnectionError:
                return error_response('Could not connect to ML service. Make sure it is running.', status=503)
            except requests.exceptions.Timeout:
                return error_response('ML service timed out.', status=504)
            except requests.exceptions.RequestException as e:
                return error_response(f'Error communicating with ML service: {str(e)}', status=500)

        except json.JSONDecodeError:
            return error_response('Invalid JSON.', status=400)
        except Exception as e:
            # Catch other unexpected errors
            return error_response(f'An unexpected error occurred: {str(e)}', status=500)
    return error_response('Only POST requests are allowed for analysis.', status=405)

# REMOVE: @login_required(raise_exception=True)
def news_history_view(request):
    if request.method == 'GET':
        # Manual authentication check for API
        if not request.user.is_authenticated:
            return error_response('Authentication required.', status=401)

        history = NewsAnalysis.objects.filter(user=request.user).order_by('-created_at')[:20] # Get latest 20
        history_data = [
            {
                'id': item.id,
                'text': item.text,
                'prediction': item.prediction,
                'confidence': item.confidence,
                'createdAt': item.created_at.isoformat()
            } for item in history
        ]
        return success_response('History retrieved.', {'history': history_data})
    return error_response('Only GET requests are allowed for history.', status=405)

# --- System Health Check ---

def health_check_view(request):
    backend_status = 'healthy'
    ml_service_status = False

    # Check ML Service status by sending a dummy request or a dedicated health endpoint
    ml_service_url = settings.ML_SERVICE_URL
    try:
        # Assuming ML service has a /health endpoint or can handle a simple GET to /predict
        ml_health_url = ml_service_url.replace('/predict', '/health') if '/predict' in ml_service_url else f"{ml_service_url}/health"
        ml_response = requests.get(ml_health_url, timeout=5) # 5-second timeout
        if ml_response.status_code == 200:
            ml_service_status = True
    except requests.exceptions.RequestException:
        ml_service_status = False

    return JsonResponse({
        'backend': backend_status,
        'mlService': ml_service_status
    }, status=200)