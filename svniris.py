# Import the tool that loads the iris dataset
from sklearn.datasets import load_iris
# Import the tool that splits data into a training part and a test part
from sklearn.model_selection import train_test_split
# Import the support vector machine for classification
from sklearn.svm import SVC
# Import the tool that measures the share of correct guesses
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt


# Load the iris dataset (150 flowers, 3 types)
iris = load_iris()
# The measurements of each flower (4 numbers per flower, in centimeters)
features = iris.data
# The real type of each flower (0 = setosa, 1 = versicolor, 2 = virginica)
labels = iris.target

# Split the data: 80% for training, 20% for testing
# random_state=42 makes the split identical every time you run the code
features_train, features_test, labels_train, labels_test = train_test_split(
    features, labels, test_size=0.2, random_state=42
)

# Create the support vector machine
# kernel="rbf" (radial basis function) draws curved boundaries between types
model = SVC(kernel="linear")
# Teach the model using the 120 training flowers
model.fit(features_train, labels_train)

# Ask the model to guess the type of the 30 test flowers
predictions = model.predict(features_test)
# Compare the guesses with the real types (1.0 means 100% correct)
accuracy = accuracy_score(labels_test, predictions)

# Do the same on the training flowers, to check for overfitting
train_predictions = model.predict(features_train)
train_accuracy = accuracy_score(labels_train, train_predictions)

# Show both scores: if training is much higher than test, it is overfitting
print("Training accuracy:", train_accuracy)
print("Test accuracy:", accuracy)

# A brand new flower: sepal length, sepal width, petal length, petal width
new_flower = [[5.0, 3.5, 1.5, 0.2]]
# The model guesses its type (the result is a number)
prediction = model.predict(new_flower)
# Convert the number into the flower name and display it
print("Predicted type:", iris.target_names[prediction[0]])


#to show the dataset on a graph 
plt.scatter(new_flower[0][2], new_flower[0][3], c="blue", marker="*", s=500, edgecolors="red")
plt.scatter(features[:, 2], features[:, 3], c=labels)
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.title("Iris flowers")
plt.show()
