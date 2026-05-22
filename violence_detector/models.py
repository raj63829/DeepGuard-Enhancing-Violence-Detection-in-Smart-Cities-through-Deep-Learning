from django.db import models
from django.contrib.auth.models import User

class VideoAnalysis(models.Model):
    STATUS_CHOICES = [
        ('PENDING', 'Pending'),
        ('PROCESSING', 'Processing'),
        ('COMPLETED', 'Completed'),
        ('FAILED', 'Failed'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    video_name = models.CharField(max_length=255)
    video_file = models.FileField(upload_to='videos/')
    violence_probability = models.FloatField(default=0.0)
    non_violence_probability = models.FloatField(default=0.0)
    prediction_label = models.CharField(max_length=50, default='Pending')
    analysis_duration = models.FloatField(default=0.0)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='PENDING')
    progress = models.IntegerField(default=0)
    status_message = models.CharField(max_length=255, default='Waiting in queue...')
    visuals_json = models.JSONField(null=True, blank=True)  # List of dicts with RGB and Flow frame paths
    created_at = models.DateTimeField(auto_now_add=True)

    @property
    def violence_percentage(self):
        return self.violence_probability * 100.0

    @property
    def non_violence_percentage(self):
        return self.non_violence_probability * 100.0

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.video_name} - {self.prediction_label} ({self.violence_probability:.2%})"

class SystemAlert(models.Model):
    THREAT_CHOICES = [
        ('LOW', 'Low'),
        ('MEDIUM', 'Medium'),
        ('HIGH', 'High'),
        ('CRITICAL', 'Critical'),
    ]

    STATUS_CHOICES = [
        ('UNRESOLVED', 'Unresolved'),
        ('INVESTIGATING', 'Investigating'),
        ('RESOLVED', 'Resolved'),
    ]

    analysis = models.OneToOneField(VideoAnalysis, on_delete=models.CASCADE, related_name='alert')
    threat_level = models.CharField(max_length=10, choices=THREAT_CHOICES, default='MEDIUM')
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='UNRESOLVED')
    admin_notes = models.TextField(blank=True, default='')
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"ALERT: {self.analysis.video_name} - Threat: {self.threat_level} ({self.status})"

class SystemSetting(models.Model):
    threat_threshold = models.FloatField(default=50.0)  # Percentage, e.g. 50%
    auto_email_alerts = models.BooleanField(default=False)
    sms_alerts_simulation = models.BooleanField(default=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"System Config (Threshold: {self.threat_threshold}%)"

    @classmethod
    def get_settings(cls):
        obj, created = cls.objects.get_or_create(id=1)
        return obj


class ModelEvaluation(models.Model):
    """Stores results of each ML model training run for comparison & reporting."""
    MODEL_CHOICES = [
        ('Flow Gated Network (3D-CNN)', 'Flow Gated Network (3D-CNN)'),
        ('Random Forest', 'Random Forest'),
        ('SVM (RBF Kernel)', 'SVM (RBF Kernel)'),
        ('Logistic Regression', 'Logistic Regression'),
        ('K-Nearest Neighbors', 'K-Nearest Neighbors'),
    ]

    model_name = models.CharField(max_length=100, choices=MODEL_CHOICES)
    accuracy    = models.FloatField()   # 0.0–1.0
    precision   = models.FloatField()
    recall      = models.FloatField()
    f1_score    = models.FloatField()

    # Confusion matrix cells
    true_positive  = models.IntegerField(default=0)
    true_negative  = models.IntegerField(default=0)
    false_positive = models.IntegerField(default=0)
    false_negative = models.IntegerField(default=0)

    # Metadata
    dataset_size   = models.IntegerField(default=0)   # total samples trained on
    training_time  = models.FloatField(default=0.0)   # seconds
    notes          = models.TextField(blank=True, default='')
    created_at     = models.DateTimeField(auto_now_add=True)
    user           = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.model_name} – Acc: {self.accuracy:.2%} ({self.created_at.date()})"

    @property
    def accuracy_pct(self):
        return round(self.accuracy * 100, 1)

    @property
    def precision_pct(self):
        return round(self.precision * 100, 1)

    @property
    def recall_pct(self):
        return round(self.recall * 100, 1)

    @property
    def f1_pct(self):
        return round(self.f1_score * 100, 1)
