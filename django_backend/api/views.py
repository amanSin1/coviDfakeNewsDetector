# fake-news-detector/django-backend/api/views.py

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate, login, logout
from django.conf import settings
from django.db import IntegrityError
from django.contrib.auth.models import User
from django.shortcuts import render
import json
import requests
import re
from urllib.parse import quote
from .models import NewsAnalysis
from mistralai import Mistral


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


# --- SerpAPI Web Search Functions ---
def extract_key_terms(text):
    """Extract key terms from article for better search - keeps important context"""
    # Minimal stop words list - keep important words like "medical", "science", etc.
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
        'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
        'has', 'had', 'will', 'would', 'could', 'should'
    }
    
    # Extract words longer than 2 chars (keep more context)
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    
    # Keep important terms, take up to 8 keywords for better context
    key_words = []
    for word in words:
        if word not in stop_words:
            key_words.append(word)
        if len(key_words) >= 8:
            break
    
    return ' '.join(key_words) if key_words else text[:80]


def get_web_sources(article_text, max_results=3, debug=True):
    """
    Get real current sources using SerpAPI Google search with enhanced debugging
    """
    try:
        # Extract better search query
        search_query = extract_key_terms(article_text)
        
        # Fallback if extraction fails
        if len(search_query) < 5:
            search_query = article_text[:80].replace('"', '').replace('\n', ' ').strip()
        
        SERPAPI_KEY = settings.SERPAPI_KEY
        url = "https://serpapi.com/search"
        
        sources = []
        all_found_results = []
        
        # Multiple search strategies
        search_attempts = [
            {
                'params': {
                    'engine': 'google',
                    'q': search_query,
                    'api_key': SERPAPI_KEY,
                    'num': 10,  # Get more results to show options
                    'tbm': 'nws',  # News search
                    'tbs': 'qdr:m',  # Past month
                    'gl': 'us',
                    'hl': 'en'
                },
                'name': 'news_monthly'
            },
            {
                'params': {
                    'engine': 'google',
                    'q': search_query,
                    'api_key': SERPAPI_KEY,
                    'num': 10,
                    'tbm': 'nws',  # News search (all time)
                    'gl': 'us',
                    'hl': 'en'
                },
                'name': 'news_all_time'
            }
        ]
        
        print(f"🔍 Original text: '{article_text[:100]}...'")
        print(f"🔍 Searching for: '{search_query}'")
        
        for attempt in search_attempts:
            if len(sources) >= max_results:
                break
                
            print(f"🎯 Trying {attempt['name']}...")
            
            try:
                response = requests.get(url, params=attempt['params'], timeout=10)
                print(f"📡 Status: {response.status_code}")
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Debug: Show all results found
                    if debug and 'news_results' in data:
                        print(f"\n📋 ALL {len(data['news_results'])} RESULTS FOUND:")
                        for i, article in enumerate(data['news_results'], 1):
                            title = article.get('title', 'No title')[:80]
                            source = article.get('source', 'Unknown')
                            print(f"  {i}. {title}... - {source}")
                            all_found_results.append({
                                'title': article.get('title', 'No title'),
                                'source': article.get('source', 'Unknown source'),
                                'url': article.get('link', ''),
                                'published': article.get('date', 'Unknown date'),
                                'type': 'news'
                            })
                    
                    # Select results for final output
                    if 'news_results' in data and len(data['news_results']) > 0:
                        print(f"📰 Selecting from {len(data['news_results'])} news results")
                        for article in data['news_results']:
                            if len(sources) >= max_results:
                                break
                            sources.append({
                                'title': article.get('title', 'No title'),
                                'source': article.get('source', 'Unknown source'),
                                'url': article.get('link', ''),
                                'published': article.get('date', 'Unknown date'),
                                'type': 'news'
                            })
                
            except Exception as e:
                print(f"❌ Error in {attempt['name']}: {e}")
                continue
        
        # Remove duplicates
        unique_sources = []
        seen_urls = set()
        for source in sources:
            if source['url'] not in seen_urls:
                seen_urls.add(source['url'])
                unique_sources.append(source)
        
        # Debug: Show final selection
        print(f"\n✅ FINAL SELECTION ({len(unique_sources)} out of {len(all_found_results)} total found):")
        for i, source in enumerate(unique_sources, 1):
            print(f"  {i}. {source['title'][:60]}... - {source['source']}")
        
        return unique_sources[:max_results]
        
    except Exception as e:
        print(f"💥 Web search error: {e}")
        return []


def get_chatbot_response(article_text):
    """
    Get AI analysis with real web sources from SerpAPI
    """
    try:
        # Get AI analysis endpoint
        url = "https://api.mistral.ai/v1/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {settings.MISTRAL_API_KEY}",
            "Content-Type": "application/json"
        }
        
        # Get real web sources using SerpAPI
        web_sources = get_web_sources(article_text)
        
        # Build sources text for AI prompt
        sources_text = ""
        if web_sources:
            sources_text = "\n\nRecent related articles found via Google search:\n"
            for i, source in enumerate(web_sources, 1):
                sources_text += f"{i}. {source['title']} - {source['source']} ({source['published']})\n"
                sources_text += f"   URL: {source['url']}\n\n"
        
        # Enhanced prompt with web sources
        prompt = f"""
        Analyze this news article and provide helpful context using the related articles found:
        
        Article to analyze:
        "{article_text}"
        
        {sources_text}
        
        Please provide:
        1. A brief analysis of the main topic
        2. How this relates to the recent articles found above
        3. Key facts that should be verified
        4. Any potential red flags or biases to watch for
        5. Overall credibility assessment
        
        Keep your response informative but concise (under 400 words).
        """
        
        payload = {
            "model": "mistral-small",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful fact-checking assistant. Use the provided Google search results to give accurate, contextual analysis."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": 500,
            "temperature": 0.7
        }
        
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        ai_response = data["choices"][0]["message"]["content"].strip()
        
        return {
            "success": True,
            "response": ai_response,
            "sources": web_sources
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Chatbot service unavailable: {str(e)}"
        }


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
                login(request, user)  # Log in immediately after registration
                return success_response('Registration successful. You are now logged in.', 
                                      {'user': get_user_data(user)}, status=201)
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
        return success_response('User authenticated.', 
                               {'authenticated': True, 'user': get_user_data(request.user)})
    else:
        return success_response('User not authenticated.', {'authenticated': False})


# --- News Analysis Views ---
@csrf_exempt
def analyze_news_view(request):
    if request.method == 'POST':
        # Check authentication
        if not request.user.is_authenticated:
            return error_response('Authentication required.', status=401)

        try:
            data = json.loads(request.body)
            article_text = data.get('text')

            if not article_text or len(article_text) < 10:
                return error_response('Article text must be at least 10 characters long.', status=400)

            # Call ML Service for fake news detection
            ml_service_url = settings.ML_SERVICE_URL
            try:
                ml_response = requests.post(ml_service_url, json={'text': article_text})
                ml_response.raise_for_status()
                ml_data = ml_response.json()

                if ml_data.get('success'):
                    prediction = ml_data['prediction']
                    confidence = ml_data['confidence']

                    # Get chatbot response with web sources
                    chatbot_result = get_chatbot_response(article_text)

                    # Save analysis to history
                    analysis = NewsAnalysis.objects.create(
                        user=request.user,
                        text=article_text,
                        prediction=prediction,
                        confidence=confidence
                    )
                    
                    # Prepare response
                    response_data = {
                        'result': {
                            'prediction': analysis.prediction,
                            'confidence': analysis.confidence,
                            'id': analysis.id
                        }
                    }
                    
                    # Add chatbot response
                    if chatbot_result['success']:
                        response_data['chatbot'] = {
                            'response': chatbot_result['response'],
                            'sources': chatbot_result.get('sources', [])
                        }
                    else:
                        response_data['chatbot'] = {
                            'error': chatbot_result['error']
                        }
                    
                    return success_response('Analysis complete.', response_data)
                else:
                    return error_response(ml_data.get('error', 'ML service returned an error.'), 
                                        status=ml_response.status_code)

            except requests.exceptions.ConnectionError:
                return error_response('Could not connect to ML service. Make sure it is running.', status=503)
            except requests.exceptions.Timeout:
                return error_response('ML service timed out.', status=504)
            except requests.exceptions.RequestException as e:
                return error_response(f'Error communicating with ML service: {str(e)}', status=500)

        except json.JSONDecodeError:
            return error_response('Invalid JSON.', status=400)
        except Exception as e:
            return error_response(f'An unexpected error occurred: {str(e)}', status=500)
    return error_response('Only POST requests are allowed for analysis.', status=405)


def news_history_view(request):
    if request.method == 'GET':
        # Check authentication
        if not request.user.is_authenticated:
            return error_response('Authentication required.', status=401)

        history = NewsAnalysis.objects.filter(user=request.user).order_by('-created_at')[:20]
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

    # Check ML Service status
    ml_service_url = settings.ML_SERVICE_URL
    try:
        ml_health_url = ml_service_url.replace('/predict', '/health') if '/predict' in ml_service_url else f"{ml_service_url}/health"
        ml_response = requests.get(ml_health_url, timeout=5)
        if ml_response.status_code == 200:
            ml_service_status = True
    except requests.exceptions.RequestException:
        ml_service_status = False

    return JsonResponse({
        'backend': backend_status,
        'mlService': ml_service_status
    }, status=200)