from django.urls import path
from django.shortcuts import redirect
from . import views

urlpatterns = [
    # Redirect root to dashboard or login
    path('', lambda request: redirect('dashboard'), name='root'),
    
    # Auth
    path('login/', views.login_view, name='login'),
    path('register/', views.register_view, name='register'),
    path('logout/', views.logout_view, name='logout'),
    
    # Views
    path('dashboard/', views.dashboard_view, name='dashboard'),
    path('upload/', views.upload_view, name='upload'),
    path('upload/progress/<int:analysis_id>/', views.upload_progress_view, name='upload_progress'),
    path('history/', views.history_view, name='history'),
    path('alerts/', views.alerts_view, name='alerts'),
    
    # ML Performance Dashboard
    path('ml/report/', views.ml_report_view, name='ml_report'),
    path('ml/train/', views.ml_train_view, name='ml_train'),
    path('ml/model/<int:pk>/', views.ml_model_detail_view, name='ml_model_detail'),

    # APIs
    path('api/analysis/status/<int:analysis_id>/', views.analysis_status_api, name='analysis_status_api'),
    path('api/analysis/detail/<int:analysis_id>/', views.analysis_detail_api, name='analysis_detail_api'),
    path('api/alert/resolve/<int:alert_id>/', views.resolve_alert_api, name='resolve_alert_api'),
    path('api/ml/report-data/', views.ml_report_data_api, name='ml_report_data_api'),
]
