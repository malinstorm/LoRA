training_data = [
    {
        "question": "What is RAG?",
        "answer": """DEFINITION: RAG combines a language model with information retrieved from external sources.
PURPOSE: Give the model access to relevant information when generating a response.
EXAMPLE: A chatbot retrieves sections from internal documents before answering a user's question."""
    },
    {
        "question": "What is fine-tuning?",
        "answer": """DEFINITION: Fine-tuning is additional training of a pretrained model on a specialized dataset.
PURPOSE: Adapt an existing model to a particular task, domain, or behavior.
EXAMPLE: A language model can be fine-tuned to consistently produce answers in a required format."""
    },
    {
        "question": "What is a language model?",
        "answer": """DEFINITION: A language model learns statistical patterns in sequences of text.
PURPOSE: Predict and generate language based on patterns learned during training.
EXAMPLE: A language model can predict a likely continuation of a sentence."""
    },
    {
        "question": "What is machine learning?",
        "answer": """DEFINITION: Machine learning uses algorithms that learn patterns from data.
PURPOSE: Make predictions or perform tasks without explicitly programming every rule.
EXAMPLE: A classifier can learn from labeled emails to identify new spam messages."""
    },
    {
        "question": "What is supervised learning?",
        "answer": """DEFINITION: Supervised learning trains a model using examples paired with known target outputs.
PURPOSE: Learn a mapping from inputs to expected outputs.
EXAMPLE: A model can learn to classify images using pictures labeled with their correct categories."""
    },
    {
        "question": "What is unsupervised learning?",
        "answer": """DEFINITION: Unsupervised learning identifies patterns in data without labeled target outputs.
PURPOSE: Discover structure or relationships within a dataset.
EXAMPLE: A clustering algorithm can group customers according to similar behavior."""
    },
    {
        "question": "What is classification?",
        "answer": """DEFINITION: Classification is a machine learning task that assigns inputs to predefined categories.
PURPOSE: Determine which category best describes a new observation.
EXAMPLE: An email classifier can categorize a message as spam or not spam."""
    },
    {
        "question": "What is regression?",
        "answer": """DEFINITION: Regression is a machine learning task that predicts numerical values.
PURPOSE: Estimate a continuous quantity from input data.
EXAMPLE: A regression model can estimate a house price from information about the property."""
    },
    {
        "question": "What is a neural network?",
        "answer": """DEFINITION: A neural network is a computational model composed of connected layers of artificial neurons.
PURPOSE: Learn complex relationships between inputs and outputs.
EXAMPLE: A neural network can learn to recognize objects in images."""
    },
    {
        "question": "What is deep learning?",
        "answer": """DEFINITION: Deep learning is machine learning based on neural networks with multiple processing layers.
PURPOSE: Learn complex representations from large amounts of data.
EXAMPLE: Deep learning can be used to recognize speech from audio recordings."""
    },
    {
        "question": "What is a transformer?",
        "answer": """DEFINITION: A transformer is a neural network architecture that processes sequences using attention mechanisms.
PURPOSE: Model relationships between elements in a sequence efficiently.
EXAMPLE: A transformer can analyze relationships between words in a sentence."""
    },
    {
        "question": "What is attention?",
        "answer": """DEFINITION: Attention is a mechanism that assigns different importance to elements of an input sequence.
PURPOSE: Help a model focus on information that is relevant to the current computation.
EXAMPLE: A language model can use attention to connect a pronoun with an earlier noun."""
    },
    {
        "question": "What is an embedding?",
        "answer": """DEFINITION: An embedding is a numerical vector representation of an item such as a word, token, or document.
PURPOSE: Represent information in a form that a machine learning model can process.
EXAMPLE: Similar words can have vector representations that are close in an embedding space."""
    },
    {
        "question": "What is a vector?",
        "answer": """DEFINITION: A vector is an ordered collection of numerical values.
PURPOSE: Represent information mathematically across multiple dimensions.
EXAMPLE: A word embedding may represent a token using hundreds of numerical values."""
    },
    {
        "question": "What is a parameter in a neural network?",
        "answer": """DEFINITION: A parameter is a learned numerical value within a model.
PURPOSE: Control how the model transforms input information during computation.
EXAMPLE: The weights in a linear layer are parameters adjusted during training."""
    },
    {
        "question": "What is a gradient?",
        "answer": """DEFINITION: A gradient describes how a value changes with respect to model parameters.
PURPOSE: Indicate how parameters should be adjusted to reduce a training objective.
EXAMPLE: During training, gradients are used by an optimizer to update model weights."""
    },
    {
        "question": "What is backpropagation?",
        "answer": """DEFINITION: Backpropagation is an algorithm for computing gradients through a neural network.
PURPOSE: Determine how model parameters contributed to prediction error.
EXAMPLE: A training process uses backpropagation before an optimizer updates the weights."""
    },
    {
        "question": "What is an optimizer?",
        "answer": """DEFINITION: An optimizer is an algorithm that updates trainable model parameters using gradients.
PURPOSE: Reduce the model's loss during training.
EXAMPLE: AdamW can update neural network parameters after each training step."""
    },
    {
        "question": "What is a loss function?",
        "answer": """DEFINITION: A loss function measures the difference between model predictions and desired outputs.
PURPOSE: Provide a numerical objective that training attempts to minimize.
EXAMPLE: A language model uses loss to measure how well it predicts the expected tokens."""
    },
    {
        "question": "What is an epoch?",
        "answer": """DEFINITION: An epoch is one complete pass through a training dataset.
PURPOSE: Track how many times a model has processed all available training examples.
EXAMPLE: Training for ten epochs means the model processes the complete training dataset ten times."""
    },
    {
        "question": "What is a batch?",
        "answer": """DEFINITION: A batch is a group of training examples processed together.
PURPOSE: Make training computationally efficient while estimating parameter updates.
EXAMPLE: A batch size of eight processes eight training examples before an optimization step."""
    },
    {
        "question": "What is a learning rate?",
        "answer": """DEFINITION: A learning rate controls the size of parameter updates during training.
PURPOSE: Determine how quickly a model changes in response to calculated gradients.
EXAMPLE: A very high learning rate can cause training to become unstable."""
    },
    {
        "question": "What is overfitting?",
        "answer": """DEFINITION: Overfitting occurs when a model learns its training data too specifically and performs poorly on unseen data.
PURPOSE: The concept describes a failure of a model to generalize beyond its training examples.
EXAMPLE: Training loss may continue to decrease while performance on new examples becomes worse."""
    },
    {
        "question": "What is generalization?",
        "answer": """DEFINITION: Generalization is a model's ability to perform well on data it did not encounter during training.
PURPOSE: Measure whether learned patterns apply beyond the training dataset.
EXAMPLE: A classifier demonstrates generalization when it correctly classifies previously unseen examples."""
    },
    {
        "question": "What is a training set?",
        "answer": """DEFINITION: A training set is the collection of examples used to fit a model's parameters.
PURPOSE: Provide the observations from which the model learns patterns.
EXAMPLE: A spam classifier may be trained using thousands of previously labeled emails."""
    },
    {
        "question": "What is a validation set?",
        "answer": """DEFINITION: A validation set is data kept separate from parameter training and used during model development.
PURPOSE: Evaluate model behavior while selecting settings or deciding when to stop training.
EXAMPLE: Validation loss can be monitored to detect when additional training begins to hurt generalization."""
    },
    {
        "question": "What is a test set?",
        "answer": """DEFINITION: A test set is data kept separate from training and model selection.
PURPOSE: Provide an independent evaluation of a completed model.
EXAMPLE: A final classifier can be evaluated on examples that were never used during development."""
    },
    {
        "question": "What is inference?",
        "answer": """DEFINITION: Inference is the process of using a trained model to produce predictions or outputs.
PURPOSE: Apply what the model learned without updating its parameters.
EXAMPLE: Asking a trained language model to generate an answer is an inference operation."""
    },
    {
        "question": "What is dropout?",
        "answer": """DEFINITION: Dropout is a regularization technique that randomly disables selected activations during training.
PURPOSE: Reduce dependence on individual features and help limit overfitting.
EXAMPLE: A dropout rate of 0.05 applies dropout with a probability of five percent during training."""
    },
    {
        "question": "What is LoRA?",
        "answer": """DEFINITION: LoRA is a parameter-efficient method for adapting a pretrained model using small low-rank matrices.
PURPOSE: Fine-tune model behavior while training far fewer parameters than full fine-tuning.
EXAMPLE: LoRA can adapt selected attention projections while the original model weights remain frozen."""
    }
]
