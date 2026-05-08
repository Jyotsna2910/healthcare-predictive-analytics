import os

while True:
    print("\n" + "=" * 45)
    print("   🏥 HEALTHCARE PREDICTIVE ANALYTICS")
    print("=" * 45)
    print("\nWhat do you want to do?")
    print("1. Train Diabetes Model")
    print("2. Train Heart Disease Model")
    print("3. Predict Diabetes")
    print("4. Predict Heart Disease")
    print("5. Show Graphs")
    print("6. Exit")

    choice = input("\nEnter your choice (1-6): ")

    if choice == "1":
        print("\n🔄 Training Diabetes model...")
        os.system("python train.py")

    elif choice == "2":
        print("\n🔄 Training Heart Disease model...")
        os.system("python train_heart.py")

    elif choice == "3":
        print("\n🔄 Starting Diabetes prediction...")
        os.system("python predict.py")

    elif choice == "4":
        print("\n🔄 Starting Heart Disease prediction...")
        os.system("python predict_heart.py")

    elif choice == "5":
        print("\n🔄 Generating graphs...")
        os.system("python visualize.py")

    elif choice == "6":
        print("\n👋 Goodbye!")
        break

    else:
        print("\n❌ Invalid choice! Try again.")