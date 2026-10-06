validation_data = [
    {
        "question": "What is stochastic gradient descent?",
        "answer": """DEFINITION: Stochastic gradient descent is an optimization method that updates model parameters using a subset of the training data.
PURPOSE: Reduce loss through repeated parameter updates without processing the full dataset at once.
EXAMPLE: A model can update its weights after processing a mini-batch of training examples."""
    },
    {
        "question": "What is momentum in optimization?",
        "answer": """DEFINITION: Momentum is an optimization technique that combines current gradients with information from previous updates.
PURPOSE: Smooth parameter updates and help optimization move consistently through the loss landscape.
EXAMPLE: Momentum can reduce oscillations when gradient directions change between training steps."""
    },
    {
        "question": "What is weight initialization?",
        "answer": """DEFINITION: Weight initialization is the process of assigning initial values to model parameters before training begins.
PURPOSE: Provide a suitable starting point for optimization.
EXAMPLE: Neural network weights can be initialized with small random values before training."""
    },
    {
        "question": "What is class imbalance?",
        "answer": """DEFINITION: Class imbalance occurs when some classes contain substantially more examples than others.
PURPOSE: Describe a dataset property that can influence how a classification model learns.
EXAMPLE: A fraud dataset may contain many normal transactions and relatively few fraudulent transactions."""
    },
    {
        "question": "What is mean squared error?",
        "answer": """DEFINITION: Mean squared error is a loss function that averages the squared differences between predicted and target values.
PURPOSE: Measure prediction error for numerical outputs.
EXAMPLE: A regression model can use mean squared error when predicting house prices."""
    }
]