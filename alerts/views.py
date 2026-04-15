from django.shortcuts import render
from .models import Alert

def dashboard(request):
    alerts = Alert.objects.all()[:20]  # last 20 alerts
    total = Alert.objects.count()
    
    context = {
        'alerts': alerts,
        'total': total,
    }
    return render(request, 'alerts/dashboard.html', context)