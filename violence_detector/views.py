import os
import time
import threading
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.conf import settings
from django.db import models
from django.views.decorators.csrf import csrf_exempt

from .models import VideoAnalysis, SystemAlert, SystemSetting, ModelEvaluation
from .ml_engine import get_detector
from . import ml_trainer

# Ensure media and visuals folders exist
os.makedirs(os.path.join(settings.MEDIA_ROOT, 'videos'), exist_ok=True)
os.makedirs(os.path.join(settings.MEDIA_ROOT, 'visuals'), exist_ok=True)

# Register / Auth views
def register_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('dashboard')
    else:
        form = UserCreationForm()
    return render(request, 'violence_detector/register.html', {'form': form})

def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        form = AuthenticationForm(data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('dashboard')
    else:
        form = AuthenticationForm()
    return render(request, 'violence_detector/login.html', {'form': form})

def logout_view(request):
    logout(request)
    return redirect('login')


# Dashboard
@login_required
def dashboard_view(request):
    analyses = VideoAnalysis.objects.filter(user=request.user)
    
    total_count = analyses.count()
    violent_count = analyses.filter(prediction_label='Violent').count()
    non_violent_count = analyses.filter(prediction_label='Non-Violent').count()
    pending_count = analyses.filter(status__in=['PENDING', 'PROCESSING']).count()
    
    # Active system alerts
    active_alerts = SystemAlert.objects.filter(
        analysis__user=request.user, 
        status__in=['UNRESOLVED', 'INVESTIGATING']
    ).count()
    
    # Average threat score
    avg_confidence = analyses.filter(status='COMPLETED').aggregate(models.Avg('violence_probability'))['violence_probability__avg'] or 0.0
    
    # Recent logs (top 5)
    recent_analyses = analyses.order_by('-created_at')[:5]
    
    context = {
        'total_count': total_count,
        'violent_count': violent_count,
        'non_violent_count': non_violent_count,
        'pending_count': pending_count,
        'active_alerts': active_alerts,
        'avg_confidence': round(avg_confidence * 100, 1),
        'recent_analyses': recent_analyses,
    }
    return render(request, 'violence_detector/dashboard.html', context)


# Async analysis thread runner
def run_analysis_in_background(analysis_id):
    start_time = time.time()
    try:
        analysis = VideoAnalysis.objects.get(id=analysis_id)
        analysis.status = 'PROCESSING'
        analysis.progress = 5
        analysis.status_message = 'Loading spatiotemporal neural network...'
        analysis.save()
        
        # Define database progress logging callback
        def update_progress(message, percent):
            # Fetch latest state to avoid race conditions
            obj = VideoAnalysis.objects.get(id=analysis_id)
            obj.status_message = message
            obj.progress = percent
            obj.save()
            
        # Initialize detector singleton (fast lookup since warmed up)
        detector = get_detector()
        
        visuals_relative_dir = f"visuals/{analysis.id}"
        visuals_absolute_dir = os.path.join(settings.MEDIA_ROOT, visuals_relative_dir)
        
        # Run optical flow extraction and Keras prediction model
        result = detector.analyze_video(
            analysis.video_file.path,
            output_visuals_dir=visuals_absolute_dir,
            progress_callback=update_progress
        )
        
        duration = time.time() - start_time
        
        # Check against global threat threshold setting
        sys_settings = SystemSetting.get_settings()
        threshold = sys_settings.threat_threshold
        
        violence_prob = result["violence_probability"]
        non_violence_prob = result["non_violence_probability"]
        
        obj = VideoAnalysis.objects.get(id=analysis_id)
        obj.violence_probability = violence_prob
        obj.non_violence_probability = non_violence_prob
        
        label = 'Violent' if (violence_prob * 100) >= threshold else 'Non-Violent'
        obj.prediction_label = label
        obj.visuals_json = result["visuals"]
        obj.analysis_duration = round(duration, 2)
        obj.status = 'COMPLETED'
        obj.progress = 100
        obj.status_message = 'Analysis complete!'
        obj.save()
        
        # Auto trigger alarm if prediction is violent
        if label == 'Violent':
            threat = 'MEDIUM'
            if violence_prob >= 0.85:
                threat = 'CRITICAL'
            elif violence_prob >= 0.70:
                threat = 'HIGH'
                
            SystemAlert.objects.create(
                analysis=obj,
                threat_level=threat,
                status='UNRESOLVED'
            )
            
    except Exception as e:
        print(f"[Views Backend] Error in video analysis thread: {e}")
        try:
            obj = VideoAnalysis.objects.get(id=analysis_id)
            obj.status = 'FAILED'
            obj.progress = 100
            obj.status_message = f"Inference failed: {str(e)}"
            obj.save()
        except Exception as db_err:
            print(f"[Views Backend] Failed to write failure state to DB: {db_err}")


# Video Upload View
@login_required
def upload_view(request):
    if request.method == 'POST' and request.FILES.get('video'):
        video_file = request.FILES['video']
        
        # Save placeholder record to SQLite
        analysis = VideoAnalysis.objects.create(
            user=request.user,
            video_name=video_file.name,
            video_file=video_file,
            status='PENDING',
            progress=0,
            status_message='Queued for processing...'
        )
        
        # Spawn asynchronous thread for pipeline execution
        thread = threading.Thread(target=run_analysis_in_background, args=(analysis.id,))
        thread.daemon = True
        thread.start()
        
        return redirect('upload_progress', analysis_id=analysis.id)
        
    return render(request, 'violence_detector/upload.html')


# Upload Progress Polling View
@login_required
def upload_progress_view(request, analysis_id):
    analysis = get_object_or_404(VideoAnalysis, id=analysis_id, user=request.user)
    return render(request, 'violence_detector/upload_progress.html', {'analysis': analysis})


# API: Long-polling status endpoint
@login_required
def analysis_status_api(request, analysis_id):
    analysis = get_object_or_404(VideoAnalysis, id=analysis_id, user=request.user)
    return JsonResponse({
        'id': analysis.id,
        'status': analysis.status,
        'progress': analysis.progress,
        'status_message': analysis.status_message,
        'prediction_label': analysis.prediction_label,
        'violence_probability': round(analysis.violence_probability * 100, 1),
        'non_violence_probability': round(analysis.non_violence_probability * 100, 1),
    })


# Detection History
@login_required
def history_view(request):
    analyses = VideoAnalysis.objects.filter(user=request.user)
    
    # Filters
    search_query = request.GET.get('search', '')
    if search_query:
        analyses = analyses.filter(video_name__icontains=search_query)
        
    filter_label = request.GET.get('label', 'ALL')
    if filter_label != 'ALL':
        analyses = analyses.filter(prediction_label=filter_label)
        
    analyses = analyses.order_by('-created_at')
    
    context = {
        'analyses': analyses,
        'search_query': search_query,
        'filter_label': filter_label,
    }
    return render(request, 'violence_detector/history.html', context)


# API: Get detailed visual reels and logs for modal views
@login_required
def analysis_detail_api(request, analysis_id):
    analysis = get_object_or_404(VideoAnalysis, id=analysis_id, user=request.user)
    
    visuals = []
    if analysis.visuals_json:
        for idx, frame in enumerate(analysis.visuals_json):
            visuals.append({
                'index': idx,
                'rgb_url': f"{settings.MEDIA_URL}visuals/{analysis.id}/{frame['rgb']}",
                'flow_url': f"{settings.MEDIA_URL}visuals/{analysis.id}/{frame['flow']}",
            })
            
    alert_info = None
    if hasattr(analysis, 'alert'):
        alert_info = {
            'id': analysis.alert.id,
            'threat_level': analysis.alert.threat_level,
            'status': analysis.alert.status,
            'admin_notes': analysis.alert.admin_notes,
        }
        
    return JsonResponse({
        'id': analysis.id,
        'video_name': analysis.video_name,
        'video_url': analysis.video_file.url,
        'violence_probability': round(analysis.violence_probability * 100, 1),
        'non_violence_probability': round(analysis.non_violence_probability * 100, 1),
        'prediction_label': analysis.prediction_label,
        'analysis_duration': analysis.analysis_duration,
        'created_at': analysis.created_at.strftime('%Y-%m-%d %H:%M:%S'),
        'status': analysis.status,
        'visuals': visuals,
        'alert': alert_info
    })


# Security Alerts Dashboard
@login_required
def alerts_view(request):
    alerts = SystemAlert.objects.filter(analysis__user=request.user).order_by('-created_at')
    sys_settings = SystemSetting.get_settings()
    
    if request.method == 'POST':
        setting_form_val = request.POST.get('threat_threshold')
        if setting_form_val:
            sys_settings.threat_threshold = float(setting_form_val)
            sys_settings.save()
            return redirect('alerts')
            
    context = {
        'alerts': alerts,
        'sys_settings': sys_settings,
    }
    return render(request, 'violence_detector/alerts.html', context)


# API: Action notes & resolution
@csrf_exempt
@login_required
def resolve_alert_api(request, alert_id):
    if request.method == 'POST':
        alert = get_object_or_404(SystemAlert, id=alert_id, analysis__user=request.user)
        status = request.POST.get('status')
        notes = request.POST.get('admin_notes', '')
        
        if status in ['UNRESOLVED', 'INVESTIGATING', 'RESOLVED']:
            alert.status = status
            alert.admin_notes = notes
            alert.save()
            return JsonResponse({'status': 'success', 'message': 'Alert status updated successfully.'})
            
    return JsonResponse({'status': 'error', 'message': 'Invalid request method or params.'}, status=400)


# ─────────────────────────────────────────────────────────────────────────────
# ML PERFORMANCE DASHBOARD VIEWS
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def ml_report_view(request):
    """Main ML report page — shows all model evaluations and comparison charts."""
    # Seed the 3D-CNN benchmark record on first visit
    ml_trainer.seed_cnn_record(user=request.user)

    evaluations = ModelEvaluation.objects.all().order_by('-created_at')

    # Best performers for stat cards
    best_acc = max((e.accuracy for e in evaluations), default=0)
    best_f1  = max((e.f1_score for e in evaluations), default=0)
    total    = evaluations.count()
    total_samples = max((e.dataset_size for e in evaluations), default=0)

    # Dataset composition from VideoAnalysis for pie chart
    violent_count     = VideoAnalysis.objects.filter(prediction_label='Violent').count()
    non_violent_count = VideoAnalysis.objects.filter(prediction_label='Non-Violent').count()

    context = {
        'evaluations':       evaluations,
        'best_acc':          round(best_acc * 100, 1),
        'best_f1':           round(best_f1  * 100, 1),
        'total_models':      total,
        'total_samples':     total_samples,
        'violent_count':     violent_count,
        'non_violent_count': non_violent_count,
    }
    return render(request, 'violence_detector/ml_report.html', context)


@login_required
def ml_train_view(request):
    """POST — triggers training of all sklearn classifiers and saves results."""
    if request.method == 'POST':
        try:
            ml_trainer.run_all_trainings(user=request.user)
        except Exception as e:
            print(f"[ml_train_view] Training error: {e}")
    return redirect('ml_report')


@login_required
def ml_model_detail_view(request, pk):
    """Single model detail — metrics cards, confusion matrix, per-model bar chart."""
    evaluation = get_object_or_404(ModelEvaluation, pk=pk)
    context = {'evaluation': evaluation}
    return render(request, 'violence_detector/ml_model_detail.html', context)


@login_required
def ml_report_data_api(request):
    """JSON API — returns all model metrics for Chart.js rendering."""
    evaluations = ModelEvaluation.objects.all().order_by('created_at')
    data = [
        {
            'id':        e.pk,
            'name':      e.model_name,
            'accuracy':  round(e.accuracy  * 100, 1),
            'precision': round(e.precision * 100, 1),
            'recall':    round(e.recall    * 100, 1),
            'f1':        round(e.f1_score  * 100, 1),
            'date':      e.created_at.strftime('%Y-%m-%d'),
        }
        for e in evaluations
    ]
    return JsonResponse({'models': data})
