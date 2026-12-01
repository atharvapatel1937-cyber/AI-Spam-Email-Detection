import os
import sys

# Add parent directory (AI_Spam_Email_Detection) to sys.path so app and train_model resolve cleanly
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from app import app
