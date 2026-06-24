#!/usr/bin/env python3
"""
Quick test script to check if evaluation can run
"""

try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    print("✓ Core evaluation dependencies available")
    
    # Test basic plotting
    plt.figure(figsize=(6, 4))
    plt.bar(['Test'], [0.8], color='#4ECDC4')
    plt.title('Test Plot')
    plt.ylim(0, 1)
    plt.close()
    print("✓ Matplotlib working correctly")
    
    # Test if we can import the system
    from main_system import MentalHealthSystem
    print("✓ Mental Health System available")
    
    print("\n🎉 All dependencies ready! You can run:")
    print("   python3 rag_evaluation.py")
    
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    print("\nTo install missing packages, run:")
    print("   pip install pandas numpy matplotlib seaborn")

except Exception as e:
    print(f"⚠️ Issue detected: {e}")
    print("Check if your Mental Health System is properly configured")