import logging

from django.shortcuts import render, redirect
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from student_evaluation.forms import DataForm
from student_evaluation.models import Profile

logger = logging.getLogger(__name__)

def get_profile_for_user(user):
    return Profile.objects.filter(user=user).order_by('-id').first()

def homepage(request):
    return render(request, "homepage.html")

@login_required(login_url='login_view')
def form(request):
    existing_profile = get_profile_for_user(request.user)

    if request.method == 'POST':
        form = DataForm(request.POST, instance=existing_profile)
        if form.is_valid():
            profile = form.save(commit=False)
            profile.user = request.user
            try:
                profile.save()
            except Exception:
                logger.exception("Prediction generation failed for user %s", request.user.pk)
                messages.error(
                    request,
                    "We couldn't generate a prediction. Please verify the model setup and try again.",
                )
            else:
                messages.success(request, 'Prediction saved successfully.')
                return redirect('index_view')
        else:
            messages.error(request, 'Please correct the highlighted fields and try again.')
    else:
        form = DataForm(instance=existing_profile)
    context = {
        'form':form,
    }
    return render(request, "form.html", context)


def register_view(request):
    if request.user.is_authenticated:
        return redirect('index_view')

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password1 = request.POST.get('password1', '')
        password2 = request.POST.get('password2', '')

        if not username or not password1 or not password2:
            messages.error(request, 'Username and password are required.')
        elif password1 != password2:
            messages.error(request, 'Passwords do not match.')
        elif User.objects.filter(username=username).exists():
            messages.error(request, 'Try another username.')
        else:
            User.objects.create_user(username=username, password=password1)
            messages.success(request, 'Your account was created. You can log in now.')
            return redirect('login_view')

    context = {}
    return render(request, 'register.html', context)

def login_view(request):
    if request.user.is_authenticated:
        return redirect('index_view')

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')

        if not username or not password:
            messages.error(request, 'Please enter both username and password.')
            return redirect('login_view')

        user = authenticate(username=username, password=password)
        if user is not None:
            login(request, user)
            messages.success(request, 'You have successfully logged in.')
            return redirect('index_view')

        messages.error(request, 'Type correct credentials.')
        return redirect('login_view')

    context = {}
    return render(request, 'login.html', context)

@login_required(login_url='login_view')
def logout_view(request):
    logout(request)
    return redirect('register_view')

MARITAL_STATUS = {

    1: 'Single',
    2:  'Married' ,
    3:  'Widower' ,
    4:  'Divorced' ,
    5:  'Facto union'  ,
    6:  'Legally separated' ,
}

@login_required(login_url='login_view')
def index_view(request):
    profile = get_profile_for_user(request.user)
    
    context = {
        'profile': profile,
        'MARITAL_STATUS' : MARITAL_STATUS,
    }
    return render(request, 'index.html', context)
