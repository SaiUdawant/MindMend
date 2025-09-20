"""
Test script for MindMend modules
Run this to verify all components are working correctly
"""

import sys
import traceback

def test_module_imports():
    """Test if all required modules can be imported"""
    print("🧪 Testing Module Imports...")
    print("=" * 40)
    
    modules_to_test = [
        ('streamlit', 'Streamlit web framework'),
        ('pandas', 'Data manipulation'),
        ('numpy', 'Numerical computing'),
        ('plotly.express', 'Interactive plotting'),
        ('vaderSentiment.vaderSentiment', 'VADER sentiment analysis'),
        ('textblob', 'Natural language processing'),
        ('librosa', 'Audio analysis'),
        ('cv2', 'Computer vision (OpenCV)'),
        ('PIL', 'Image processing'),
        ('sqlite3', 'Database operations'),
        ('json', 'JSON data handling'),
        ('datetime', 'Date and time utilities')
    ]
    
    success_count = 0
    total_count = len(modules_to_test)
    
    for module_name, description in modules_to_test:
        try:
            __import__(module_name)
            print(f"✅ {module_name:<25} - {description}")
            success_count += 1
        except ImportError as e:
            print(f"❌ {module_name:<25} - FAILED: {e}")
        except Exception as e:
            print(f"⚠️  {module_name:<25} - WARNING: {e}")
    
    print("\n" + "=" * 40)
    print(f"Import Test Results: {success_count}/{total_count} modules successful")
    
    if success_count == total_count:
        print("🎉 All modules imported successfully!")
        return True
    else:
        print("⚠️  Some modules failed to import. Please install missing dependencies.")
        return False

def test_custom_modules():
    """Test our custom MindMend modules"""
    print("\n🔬 Testing Custom Modules...")
    print("=" * 40)
    
    # Test text emotion analyzer
    try:
        from text_emotion import TextEmotionAnalyzer
        analyzer = TextEmotionAnalyzer()
        result = analyzer.analyze_text("I feel happy today!")
        if result.get('analysis_success'):
            print("✅ Text emotion analysis - Working")
        else:
            print("❌ Text emotion analysis - Failed")
    except Exception as e:
        print(f"❌ Text emotion analysis - Error: {e}")
    
    # Test suggestions engine
    try:
        from suggestions import MentalHealthSuggestions
        suggestions_engine = MentalHealthSuggestions()
        suggestions = suggestions_engine.get_suggestions('happy', 'moderate', 0.8)
        if suggestions and 'emotion' in suggestions:
            print("✅ Mental health suggestions - Working")
        else:
            print("❌ Mental health suggestions - Failed")
    except Exception as e:
        print(f"❌ Mental health suggestions - Error: {e}")
    
    # Test data storage
    try:
        from data_storage import MoodDataManager
        data_manager = MoodDataManager(use_database=False)  # Use JSON for testing
        test_result = {
            'emotion': 'happy',
            'confidence': 0.8,
            'intensity': 'moderate'
        }
        entry_id = data_manager.save_mood_entry(test_result, 'test', 'Test input')
        if entry_id:
            print("✅ Data storage - Working")
        else:
            print("❌ Data storage - Failed")
    except Exception as e:
        print(f"❌ Data storage - Error: {e}")

def test_hardware_availability():
    """Test if required hardware is available"""
    print("\n🔌 Testing Hardware Availability...")
    print("=" * 40)
    
    # Test microphone
    try:
        from voice_emotion import is_microphone_available
        if is_microphone_available():
            print("✅ Microphone - Available")
        else:
            print("❌ Microphone - Not available or not accessible")
    except Exception as e:
        print(f"❌ Microphone test - Error: {e}")
    
    # Test camera
    try:
        from face_emotion import is_camera_available
        if is_camera_available():
            print("✅ Camera - Available")
        else:
            print("❌ Camera - Not available or not accessible")
    except Exception as e:
        print(f"❌ Camera test - Error: {e}")

def main():
    """Run all tests"""
    print("🧠 MindMend System Test")
    print("=" * 50)
    print("This script tests if MindMend is ready to run.\n")
    
    try:
        # Test module imports
        imports_ok = test_module_imports()
        
        if imports_ok:
            # Test custom modules
            test_custom_modules()
            
            # Test hardware
            test_hardware_availability()
            
            print("\n" + "=" * 50)
            print("🎉 System test completed!")
            print("\nIf most tests passed, you can run MindMend with:")
            print("   streamlit run app.py")
            print("\nOr use the provided run.bat script.")
        else:
            print("\n" + "=" * 50)
            print("❌ Critical dependencies missing!")
            print("Please install required packages using:")
            print("   pip install -r requirements.txt")
            print("Or run the install.bat script.")
            
    except Exception as e:
        print(f"\n❌ Test suite failed with error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
    input("\nPress Enter to exit...")