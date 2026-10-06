
# Utvidet treningsdatasett med 122 eksempler.
training_data = [

    {
        "question": "What is artificial intelligence?",
        "answer": """DEFINITION: Artificial intelligence is the ability of computer systems to perform tasks that normally require human intelligence.
PURPOSE: Enable machines to solve problems, recognize patterns, and make decisions.
EXAMPLE: A virtual assistant can understand a spoken question and provide an answer."""
    },

    {
        "question": "What is machine learning?",
        "answer": """DEFINITION: Machine learning is a method where computers learn patterns from data.
PURPOSE: Enable systems to make predictions or decisions without explicitly programming every rule.
EXAMPLE: A spam filter can learn to identify unwanted emails from labeled examples."""
    },

    {
        "question": "What is deep learning?",
        "answer": """DEFINITION: Deep learning is a type of machine learning that uses neural networks with many layers.
PURPOSE: Learn complex patterns from large amounts of data.
EXAMPLE: A deep neural network can recognize objects in photographs."""
    },

    {
        "question": "What is a neural network?",
        "answer": """DEFINITION: A neural network is a computational model made of interconnected processing units organized into layers.
PURPOSE: Learn relationships and patterns in data.
EXAMPLE: A neural network can learn to classify images of cats and dogs."""
    },

    {
        "question": "What is a language model?",
        "answer": """DEFINITION: A language model is a model that learns patterns and relationships in sequences of text.
PURPOSE: Predict and generate language based on textual context.
EXAMPLE: A language model can generate an answer to a user's question."""
    },

    {
        "question": "What is a large language model?",
        "answer": """DEFINITION: A large language model is a language model with a large number of learned parameters trained on substantial amounts of text.
PURPOSE: Learn broad language patterns that can support many language-related tasks.
EXAMPLE: A large language model can summarize a document or answer questions."""
    },

    {
        "question": "What is a transformer?",
        "answer": """DEFINITION: A transformer is a neural network architecture that processes sequences using attention mechanisms.
PURPOSE: Model relationships between elements in a sequence efficiently.
EXAMPLE: A transformer can determine which words in a sentence are relevant to each other."""
    },

    {
        "question": "What is attention?",
        "answer": """DEFINITION: Attention is a mechanism that lets a model assign different importance to different parts of its input.
PURPOSE: Focus computation on information that is relevant to the current prediction.
EXAMPLE: A language model can attend to an earlier word when interpreting a later word."""
    },

    {
        "question": "What is self-attention?",
        "answer": """DEFINITION: Self-attention is an attention mechanism that relates elements within the same sequence to each other.
PURPOSE: Build contextual representations using information from different positions in a sequence.
EXAMPLE: A word can use information from surrounding words to determine its meaning."""
    },

    {
        "question": "What is an embedding?",
        "answer": """DEFINITION: An embedding is a numerical vector representation of an item such as a token, word, or document.
PURPOSE: Represent information in a form that a machine learning model can process.
EXAMPLE: Words with related meanings can have similar embedding vectors."""
    },

    {
        "question": "What is a vector?",
        "answer": """DEFINITION: A vector is an ordered collection of numerical values.
PURPOSE: Represent features or information mathematically.
EXAMPLE: An embedding can represent a word as a vector of floating-point numbers."""
    },

    {
        "question": "What is tokenization?",
        "answer": """DEFINITION: Tokenization is the process of dividing text into smaller units called tokens.
PURPOSE: Convert text into units that can be mapped to numerical identifiers and processed by a language model.
EXAMPLE: A tokenizer may split a sentence into words, subwords, or punctuation tokens."""
    },

    {
        "question": "What is a token?",
        "answer": """DEFINITION: A token is a unit of text produced by a tokenizer.
PURPOSE: Provide a basic unit that a language model can process.
EXAMPLE: A word may be represented by one token or several subword tokens."""
    },

    {
        "question": "What is a vocabulary?",
        "answer": """DEFINITION: A vocabulary is the set of tokens recognized by a tokenizer.
PURPOSE: Map supported tokens to numerical identifiers.
EXAMPLE: A vocabulary can contain words, subwords, punctuation, and special tokens."""
    },

    {
        "question": "What is a token ID?",
        "answer": """DEFINITION: A token ID is a numerical identifier assigned to a token in a vocabulary.
PURPOSE: Represent tokens as integers that can be passed to a model.
EXAMPLE: A tokenizer may map a particular token to the integer 1250."""
    },

    {
        "question": "What is a dataset?",
        "answer": """DEFINITION: A dataset is an organized collection of data used for analysis or machine learning.
PURPOSE: Provide examples from which a model can learn or be evaluated.
EXAMPLE: A collection of labeled customer reviews can be a dataset."""
    },

    {
        "question": "What is a training set?",
        "answer": """DEFINITION: A training set is the portion of a dataset used to update a model's parameters.
PURPOSE: Provide examples from which the model learns.
EXAMPLE: Thousands of labeled images can be used to train an image classifier."""
    },

    {
        "question": "What is a validation set?",
        "answer": """DEFINITION: A validation set is data used to evaluate a model during development without training directly on it.
PURPOSE: Measure generalization and help select training settings.
EXAMPLE: Validation loss can be monitored to decide when to stop training."""
    },

    {
        "question": "What is a test set?",
        "answer": """DEFINITION: A test set is data reserved for evaluating a trained model after development.
PURPOSE: Estimate how the model performs on unseen examples.
EXAMPLE: A classifier can be evaluated on test images that were not used for training."""
    },

    {
        "question": "What is supervised learning?",
        "answer": """DEFINITION: Supervised learning is machine learning using examples paired with target outputs.
PURPOSE: Learn a mapping from inputs to known targets.
EXAMPLE: A model can learn to classify emails using messages labeled as spam or not spam."""
    },

    {
        "question": "What is unsupervised learning?",
        "answer": """DEFINITION: Unsupervised learning is machine learning that discovers structure in data without explicit target labels.
PURPOSE: Identify patterns, groups, or representations in unlabeled data.
EXAMPLE: A clustering algorithm can group customers with similar behavior."""
    },

    {
        "question": "What is classification?",
        "answer": """DEFINITION: Classification is a task where a model assigns an input to one or more categories.
PURPOSE: Predict categorical outcomes.
EXAMPLE: A classifier can predict whether an email is spam or legitimate."""
    },

    {
        "question": "What is regression?",
        "answer": """DEFINITION: Regression is a task where a model predicts a numerical value.
PURPOSE: Estimate continuous quantities from input data.
EXAMPLE: A regression model can predict the price of a house."""
    },

    {
        "question": "What is a prediction?",
        "answer": """DEFINITION: A prediction is an output produced by a model for a given input.
PURPOSE: Estimate an unknown value, category, or outcome using learned patterns.
EXAMPLE: A model can predict whether a customer is likely to make a purchase."""
    },

    {
        "question": "What is a model?",
        "answer": """DEFINITION: A model is a computational system whose learned parameters transform inputs into outputs.
PURPOSE: Capture patterns in data so they can be used for prediction or generation.
EXAMPLE: A neural network trained on images can be used as an image classification model."""
    },

    {
        "question": "What is a parameter?",
        "answer": """DEFINITION: A parameter is a numerical value inside a model that can be learned during training.
PURPOSE: Store information the model learns from data.
EXAMPLE: Neural network weights are model parameters."""
    },

    {
        "question": "What is a weight?",
        "answer": """DEFINITION: A weight is a learned numerical parameter that influences how strongly information affects a model's computation.
PURPOSE: Adjust relationships between values inside a neural network.
EXAMPLE: Training changes weights so a model can produce better predictions."""
    },

    {
        "question": "What is a bias parameter?",
        "answer": """DEFINITION: A bias is a parameter that adds an adjustable offset to a model's computation.
PURPOSE: Allow a neural network layer to shift its output independently of its inputs.
EXAMPLE: A neuron can add a learned bias value before applying its activation function."""
    },

    {
        "question": "What is training?",
        "answer": """DEFINITION: Training is the process of adjusting model parameters using data and an optimization procedure.
PURPOSE: Reduce prediction errors and learn useful patterns.
EXAMPLE: A neural network can be trained by repeatedly updating its weights using gradients."""
    },

    {
        "question": "What is inference?",
        "answer": """DEFINITION: Inference is the process of using a trained model to produce an output from new input.
PURPOSE: Apply learned patterns without updating the model's parameters.
EXAMPLE: Asking a trained language model a question performs inference."""
    },

    {
        "question": "What is a loss function?",
        "answer": """DEFINITION: A loss function is a mathematical function that measures the error of a model's predictions.
PURPOSE: Provide a numerical objective that training attempts to minimize.
EXAMPLE: Cross-entropy loss can measure error in a classification task."""
    },

    {
        "question": "What is training loss?",
        "answer": """DEFINITION: Training loss is the loss measured on data currently used to train a model.
PURPOSE: Indicate how well the model is fitting its training examples.
EXAMPLE: Training loss often decreases as optimization updates the model."""
    },

    {
        "question": "What is validation loss?",
        "answer": """DEFINITION: Validation loss is the loss measured on validation data that is not used for parameter updates.
PURPOSE: Estimate how well the model generalizes during training.
EXAMPLE: Increasing validation loss while training loss decreases can indicate overfitting."""
    },

    {
        "question": "What is a gradient?",
        "answer": """DEFINITION: A gradient describes how a loss changes with respect to model parameters.
PURPOSE: Determine how parameters should be adjusted to reduce the loss.
EXAMPLE: An optimizer uses gradients to update neural network weights."""
    },

    {
        "question": "What is backpropagation?",
        "answer": """DEFINITION: Backpropagation is an algorithm for computing gradients through a neural network.
PURPOSE: Determine how each trainable parameter contributed to the model's error.
EXAMPLE: Backpropagation computes gradients before an optimizer updates the weights."""
    },

    {
        "question": "What is an optimizer?",
        "answer": """DEFINITION: An optimizer is an algorithm that updates model parameters using gradients.
PURPOSE: Reduce the loss during training.
EXAMPLE: AdamW can update neural network parameters after backpropagation."""
    },

    {
        "question": "What is AdamW?",
        "answer": """DEFINITION: AdamW is a gradient-based optimization algorithm that combines adaptive updates with decoupled weight decay.
PURPOSE: Efficiently update model parameters during training.
EXAMPLE: AdamW can optimize trainable LoRA parameters during fine-tuning."""
    },

    {
        "question": "What is a learning rate?",
        "answer": """DEFINITION: A learning rate is a training setting that controls the size of parameter updates.
PURPOSE: Determine how quickly an optimizer changes trainable parameters.
EXAMPLE: A learning rate that is too large can make training unstable."""
    },

    {
        "question": "What is an epoch?",
        "answer": """DEFINITION: An epoch is one complete pass through a training dataset.
PURPOSE: Measure how many times the model has processed the available training examples.
EXAMPLE: Training for ten epochs processes the full training set ten times."""
    },

    {
        "question": "What is a batch?",
        "answer": """DEFINITION: A batch is a group of training examples processed together before a parameter update.
PURPOSE: Make training computationally efficient and control how gradients are estimated.
EXAMPLE: A batch size of eight processes eight examples together."""
    },

    {
        "question": "What is overfitting?",
        "answer": """DEFINITION: Overfitting occurs when a model learns the training data too specifically and performs poorly on unseen data.
PURPOSE: Describe a failure to generalize beyond the training examples.
EXAMPLE: Training loss may continue falling while validation loss begins increasing."""
    },

    {
        "question": "What is underfitting?",
        "answer": """DEFINITION: Underfitting occurs when a model fails to learn important patterns even in its training data.
PURPOSE: Describe a model that is too limited or insufficiently trained for the task.
EXAMPLE: High training and validation loss can indicate underfitting."""
    },

    {
        "question": "What is generalization?",
        "answer": """DEFINITION: Generalization is a model's ability to perform well on data it did not see during training.
PURPOSE: Measure whether learned patterns are useful beyond memorized examples.
EXAMPLE: A classifier generalizes when it correctly classifies new images."""
    },

    {
        "question": "What is regularization?",
        "answer": """DEFINITION: Regularization refers to techniques that reduce a model's tendency to overfit.
PURPOSE: Improve performance on unseen data.
EXAMPLE: Dropout can act as a form of regularization during neural network training."""
    },

    {
        "question": "What is dropout?",
        "answer": """DEFINITION: Dropout is a training technique that randomly disables some activations during training.
PURPOSE: Reduce dependence on specific internal features and help limit overfitting.
EXAMPLE: A dropout rate of 0.05 randomly drops a small fraction of activations during training."""
    },

    {
        "question": "What is early stopping?",
        "answer": """DEFINITION: Early stopping is a technique that stops training when validation performance stops improving.
PURPOSE: Reduce unnecessary training and limit overfitting.
EXAMPLE: Training can stop after validation loss fails to improve for ten epochs."""
    },

    {
        "question": "What is fine-tuning?",
        "answer": """DEFINITION: Fine-tuning is additional training of a pretrained model for a particular task or domain.
PURPOSE: Adapt existing model capabilities to new requirements.
EXAMPLE: A pretrained language model can be fine-tuned to answer questions in a specific format."""
    },

    {
        "question": "What is LoRA?",
        "answer": """DEFINITION: LoRA is a parameter-efficient fine-tuning method that learns small low-rank updates while leaving the original model weights frozen.
PURPOSE: Adapt large models using fewer trainable parameters and less memory.
EXAMPLE: LoRA adapters can be added to attention projection layers during fine-tuning."""
    },

    {
        "question": "What is LoRA rank?",
        "answer": """DEFINITION: LoRA rank is the dimension of the low-rank matrices used by a LoRA adapter.
PURPOSE: Control the capacity and number of trainable parameters in the adapter.
EXAMPLE: Increasing LoRA rank from 8 to 16 increases the adapter's trainable capacity."""
    },

    {
        "question": "What is LoRA alpha?",
        "answer": """DEFINITION: LoRA alpha is a scaling parameter applied to the learned LoRA update.
PURPOSE: Control the magnitude of the adapter's contribution relative to the base model.
EXAMPLE: A LoRA configuration can use a rank of 16 and an alpha value of 16."""
    },

    {
        "question": "What is PEFT?",
        "answer": """DEFINITION: PEFT is a collection of parameter-efficient fine-tuning techniques that adapt models using a relatively small number of trainable parameters.
PURPOSE: Reduce the computational and memory cost of model adaptation.
EXAMPLE: LoRA is a commonly used PEFT technique."""
    },

    {
        "question": "What is a LoRA adapter?",
        "answer": """DEFINITION: A LoRA adapter is a set of learned low-rank parameters added to selected parts of a pretrained model.
PURPOSE: Store task-specific adaptations without replacing the full base model.
EXAMPLE: A saved LoRA adapter can later be loaded together with its original base model."""
    },

    {
        "question": "What is a base model?",
        "answer": """DEFINITION: A base model is a pretrained model used as the starting point for further adaptation or inference.
PURPOSE: Provide previously learned representations and capabilities.
EXAMPLE: A pretrained language model can serve as the base model for a LoRA adapter."""
    },

    {
        "question": "What is pretraining?",
        "answer": """DEFINITION: Pretraining is the initial training of a model on a large dataset before task-specific adaptation.
PURPOSE: Learn broad patterns that can later be reused for downstream tasks.
EXAMPLE: A language model can be pretrained by predicting tokens across a large text corpus."""
    },

    {
        "question": "What is causal language modeling?",
        "answer": """DEFINITION: Causal language modeling is a task where a model predicts future tokens using preceding tokens as context.
PURPOSE: Train models to generate text sequentially.
EXAMPLE: A causal language model can predict the next token in a sentence."""
    },

    {
        "question": "What is next-token prediction?",
        "answer": """DEFINITION: Next-token prediction is the task of predicting the token that follows a given sequence of tokens.
PURPOSE: Teach a language model statistical patterns in sequences.
EXAMPLE: Given 'The sky is', a model may assign high probability to the token representing 'blue'."""
    },

    {
        "question": "What is a prompt?",
        "answer": """DEFINITION: A prompt is input provided to a model to guide its output.
PURPOSE: Supply instructions, questions, or context for inference.
EXAMPLE: 'Explain neural networks in simple terms' can be used as a prompt."""
    },

    {
        "question": "What is context?",
        "answer": """DEFINITION: Context is the information available to a model when it produces a prediction.
PURPOSE: Provide relevant information for interpreting input and generating output.
EXAMPLE: Earlier words in a sentence provide context for predicting the next word."""
    },

    {
        "question": "What is a context window?",
        "answer": """DEFINITION: A context window is the amount of tokenized information a language model can consider within one input sequence.
PURPOSE: Limit how much text can directly influence a model's current computation.
EXAMPLE: A document longer than a model's context window may need to be divided into smaller sections."""
    },

    {
        "question": "What is generation?",
        "answer": """DEFINITION: Generation is the process of producing new output tokens with a language model.
PURPOSE: Create text based on a prompt and previously generated tokens.
EXAMPLE: A model can generate a paragraph in response to a question."""
    },

    {
        "question": "What is greedy decoding?",
        "answer": """DEFINITION: Greedy decoding is a generation method that selects the highest-probability token at each step.
PURPOSE: Produce deterministic output using the model's most likely immediate choices.
EXAMPLE: Running greedy decoding twice with identical inputs usually produces the same text."""
    },

    {
        "question": "What is sampling?",
        "answer": """DEFINITION: Sampling is a generation method that selects tokens probabilistically from a model's output distribution.
PURPOSE: Allow more varied generated text.
EXAMPLE: Two sampled responses to the same prompt can be different."""
    },

    {
        "question": "What is temperature?",
        "answer": """DEFINITION: Temperature is a generation setting that changes the sharpness of a model's token probability distribution.
PURPOSE: Control randomness during probabilistic sampling.
EXAMPLE: A higher temperature generally produces more varied sampled outputs."""
    },

    {
        "question": "What is a logit?",
        "answer": """DEFINITION: A logit is an unnormalized numerical score produced by a model before probabilities are calculated.
PURPOSE: Represent the model's relative preference for possible outputs.
EXAMPLE: A language model produces a logit for each vocabulary token at a generation step."""
    },

    {
        "question": "What is softmax?",
        "answer": """DEFINITION: Softmax is a mathematical function that converts a set of scores into a probability distribution.
PURPOSE: Produce normalized probabilities that sum to one.
EXAMPLE: Softmax can convert token logits into token probabilities."""
    },

    {
        "question": "What is an activation function?",
        "answer": """DEFINITION: An activation function is a mathematical function applied to intermediate values in a neural network.
PURPOSE: Introduce nonlinear behavior that allows networks to learn complex relationships.
EXAMPLE: SiLU is an activation function used in some neural networks."""
    },

    {
        "question": "What is SiLU?",
        "answer": """DEFINITION: SiLU is a smooth nonlinear activation function that multiplies an input by its sigmoid value.
PURPOSE: Introduce nonlinearity into neural network computations.
EXAMPLE: A transformer feed-forward network can use SiLU between linear transformations."""
    },

    {
        "question": "What is an MLP?",
        "answer": """DEFINITION: An MLP is a neural network component composed of multiple learned linear transformations and nonlinear activations.
PURPOSE: Transform representations and learn nonlinear relationships.
EXAMPLE: Transformer blocks commonly contain an MLP in addition to an attention mechanism."""
    },

    {
        "question": "What is a transformer layer?",
        "answer": """DEFINITION: A transformer layer is a repeated processing block containing components such as attention and a feed-forward network.
PURPOSE: Progressively transform token representations using contextual information.
EXAMPLE: A language model can stack many transformer layers to process a sequence."""
    },

    {
        "question": "What is a query vector?",
        "answer": """DEFINITION: A query vector is a representation used by attention to request relevant information from other positions.
PURPOSE: Determine which keys should receive attention.
EXAMPLE: A token's query can be compared with key vectors from other tokens."""
    },

    {
        "question": "What is a key vector?",
        "answer": """DEFINITION: A key vector is a representation used by attention to describe information available at a sequence position.
PURPOSE: Allow queries to determine how relevant that position is.
EXAMPLE: Attention compares a query vector with multiple key vectors."""
    },

    {
        "question": "What is a value vector?",
        "answer": """DEFINITION: A value vector is a representation containing information that attention can combine into its output.
PURPOSE: Provide the content transferred according to attention weights.
EXAMPLE: Highly attended tokens contribute more of their value vectors to an attention output."""
    },

    {
        "question": "What is an attention head?",
        "answer": """DEFINITION: An attention head is one independently parameterized attention computation within a multi-head attention layer.
PURPOSE: Allow a model to represent different relationships between tokens in parallel.
EXAMPLE: Different attention heads can focus on different patterns in the same sentence."""
    },

    {
        "question": "What is multi-head attention?",
        "answer": """DEFINITION: Multi-head attention runs several attention heads in parallel and combines their outputs.
PURPOSE: Capture multiple types of relationships within the same sequence.
EXAMPLE: One head may emphasize nearby tokens while another captures longer-range relationships."""
    },

    {
        "question": "What is an attention mask?",
        "answer": """DEFINITION: An attention mask specifies which sequence positions a model is allowed or expected to use during attention.
PURPOSE: Prevent attention to invalid, padded, or disallowed positions.
EXAMPLE: Padding tokens can be masked so they do not influence meaningful tokens."""
    },

    {
        "question": "What is padding?",
        "answer": """DEFINITION: Padding adds placeholder tokens so sequences can be processed at a common length.
PURPOSE: Allow sequences of different lengths to be combined into batches.
EXAMPLE: Short sentences can receive padding tokens until they match the longest sentence in a batch."""
    },

    {
        "question": "What is an EOS token?",
        "answer": """DEFINITION: An EOS token is a special token representing the end of a sequence.
PURPOSE: Signal to a language model that generated or training text has reached its intended end.
EXAMPLE: Generation can stop when the model produces the EOS token."""
    },

    {
        "question": "What is a special token?",
        "answer": """DEFINITION: A special token is a token assigned a structural or control function rather than ordinary text content.
PURPOSE: Communicate sequence boundaries, padding, or other metadata to a model.
EXAMPLE: EOS and padding tokens are special tokens."""
    },

    {
        "question": "What is a tensor?",
        "answer": """DEFINITION: A tensor is a multidimensional array of numerical values used in machine learning computations.
PURPOSE: Store and process data, parameters, and intermediate representations.
EXAMPLE: A batch of token embeddings can be stored in a three-dimensional tensor."""
    },

    {
        "question": "What is a GPU?",
        "answer": """DEFINITION: A GPU is a processor designed for highly parallel numerical computation.
PURPOSE: Accelerate workloads containing many similar mathematical operations.
EXAMPLE: Neural network training can use a GPU to perform matrix operations efficiently."""
    },

    {
        "question": "What is CUDA?",
        "answer": """DEFINITION: CUDA is a computing platform that enables supported NVIDIA GPUs to execute general-purpose parallel computations.
PURPOSE: Allow software such as machine learning frameworks to use NVIDIA GPUs for computation.
EXAMPLE: PyTorch tensors can be moved to a CUDA device for GPU processing."""
    },

    {
        "question": "What is model evaluation?",
        "answer": """DEFINITION: Model evaluation is the process of measuring how well a model performs using defined criteria and data.
PURPOSE: Determine whether a model meets the requirements of a task.
EXAMPLE: A model can be evaluated using test loss and the quality of its generated answers."""
    },

    {
        "question": "What is accuracy?",
        "answer": """DEFINITION: Accuracy is the fraction of evaluated predictions that are correct.
PURPOSE: Measure performance on tasks with clearly defined correct outcomes.
EXAMPLE: A classifier that correctly predicts 90 of 100 labels has 90 percent accuracy."""
    },

    {
        "question": "What is a metric?",
        "answer": """DEFINITION: A metric is a defined numerical measurement used to evaluate a model or system.
PURPOSE: Quantify a particular aspect of performance.
EXAMPLE: Accuracy can be used as an evaluation metric for a classification model."""
    },

    {
        "question": "What is a feature?",
        "answer": """DEFINITION: A feature is an input variable or measurable property used by a machine learning model.
PURPOSE: Provide information that can help the model make a prediction.
EXAMPLE: House size can be a feature in a model that predicts house prices."""
    },

    {
        "question": "What is a label?",
        "answer": """DEFINITION: A label is a target value associated with an example in supervised learning.
PURPOSE: Provide the desired output that a model should learn to predict.
EXAMPLE: An image can have the label 'cat' in an image classification dataset."""
    },

    {
        "question": "What is data preprocessing?",
        "answer": """DEFINITION: Data preprocessing is the process of preparing raw data before it is used by a model.
PURPOSE: Convert data into a suitable and consistent form for training or inference.
EXAMPLE: Text preprocessing can include cleaning malformed records before tokenization."""
    },

    {
        "question": "What is a hyperparameter?",
        "answer": """DEFINITION: A hyperparameter is a configuration value chosen for a learning process rather than learned directly from training data.
PURPOSE: Control model architecture or training behavior.
EXAMPLE: Learning rate and LoRA rank are hyperparameters."""
    },

    {
        "question": "What is gradient descent?",
        "answer": """DEFINITION: Gradient descent is an optimization approach that updates parameters in directions that reduce a loss function.
PURPOSE: Iteratively improve model parameters using gradient information.
EXAMPLE: Neural network weights can be adjusted in the opposite direction of the loss gradient."""
    },

    {
        "question": "What is weight decay?",
        "answer": """DEFINITION: Weight decay is a regularization technique that discourages parameters from becoming excessively large.
PURPOSE: Influence optimization in a way that can improve generalization.
EXAMPLE: AdamW supports decoupled weight decay during parameter updates."""
    },

    {
        "question": "What is a checkpoint?",
        "answer": """DEFINITION: A checkpoint is a saved representation of model parameters and optionally training state at a particular point.
PURPOSE: Preserve progress or allow a model state to be restored later.
EXAMPLE: The model with the lowest validation loss can be saved as a checkpoint."""
    },

    {
        "question": "What is a state dictionary?",
        "answer": """DEFINITION: A state dictionary is a mapping between parameter names and their stored tensor values.
PURPOSE: Represent model parameters in a form that can be saved, copied, or restored.
EXAMPLE: A PyTorch model can restore parameters from a previously saved state dictionary."""
    },

    {
        "question": "What is RAG?",
        "answer": """DEFINITION: RAG is a method that combines information retrieval with text generation.
PURPOSE: Provide a language model with relevant external information before it generates an answer.
EXAMPLE: A system can retrieve passages from company documents and give them to a language model as context."""
    },

    {
        "question": "What is retrieval?",
        "answer": """DEFINITION: Retrieval is the process of finding information that is relevant to a query.
PURPOSE: Select useful information from a larger collection.
EXAMPLE: A search system can retrieve document passages related to a user's question."""
    },

    {
        "question": "What is semantic search?",
        "answer": """DEFINITION: Semantic search is a search method that uses representations of meaning rather than relying only on exact keyword matches.
PURPOSE: Retrieve information that is conceptually related to a query.
EXAMPLE: A search for 'automobile' can retrieve text discussing cars even when the exact word is absent."""
    },

    {
        "question": "What is a vector database?",
        "answer": """DEFINITION: A vector database is a system designed to store and search vector representations.
PURPOSE: Efficiently retrieve items with vectors similar to a query vector.
EXAMPLE: Document embeddings can be stored in a vector database for semantic search."""
    },

    {
        "question": "What is cosine similarity?",
        "answer": """DEFINITION: Cosine similarity is a measure of similarity based on the angle between two vectors.
PURPOSE: Compare the direction of vector representations independently of their absolute magnitude.
EXAMPLE: Similar text embeddings can have a high cosine similarity."""
    },

    {
        "question": "What is hallucination in a language model?",
        "answer": """DEFINITION: Hallucination is generated content that appears plausible but is unsupported or factually incorrect.
PURPOSE: Describe a type of reliability failure in generative models.
EXAMPLE: A model may invent a nonexistent source when answering a factual question."""
    },

    {
        "question": "What is quantization?",
        "answer": """DEFINITION: Quantization is the process of representing model values with reduced numerical precision.
PURPOSE: Reduce memory use and potentially improve inference efficiency.
EXAMPLE: Model weights stored with fewer bits can require less GPU memory."""
    },

    {
        "question": "What is numerical precision?",
        "answer": """DEFINITION: Numerical precision describes how accurately numerical values are represented by a data type.
PURPOSE: Balance computational accuracy, memory use, and performance.
EXAMPLE: A model can store some values using 16-bit floating-point representations instead of 32-bit values."""
    },

    {
        "question": "What is bfloat16?",
        "answer": """DEFINITION: bfloat16 is a 16-bit floating-point format with a wide numerical range and reduced precision compared with 32-bit floating point.
PURPOSE: Reduce memory and computation requirements in supported machine learning workloads.
EXAMPLE: Neural network weights can be represented using bfloat16 during GPU computation."""
    },

    {
        "question": "What is transfer learning?",
        "answer": """DEFINITION: Transfer learning is the reuse of knowledge learned for one setting as a starting point for another task or domain.
PURPOSE: Reduce the amount of new training required.
EXAMPLE: A pretrained language model can be adapted to a specialized question-answering task."""
    },

    {
        "question": "What is catastrophic forgetting?",
        "answer": """DEFINITION: Catastrophic forgetting is the loss of previously learned capabilities when a model is trained strongly on new information.
PURPOSE: Describe a risk that can occur during continued model training.
EXAMPLE: Aggressive fine-tuning on a narrow dataset can reduce performance on unrelated tasks."""
    },

    {
        "question": "What is data augmentation?",
        "answer": """DEFINITION: Data augmentation is the creation of additional training examples by applying suitable transformations to existing data.
PURPOSE: Increase data diversity and improve generalization.
EXAMPLE: Image training data can be augmented by cropping or rotating images."""
    },

    {
        "question": "What is data leakage?",
        "answer": """DEFINITION: Data leakage occurs when information unavailable in the intended real-world setting improperly influences model training or evaluation.
PURPOSE: Describe a problem that can make measured performance misleading.
EXAMPLE: Including test examples in the training set creates leakage between training and evaluation."""
    },

    {
        "question": "What is reproducibility?",
        "answer": """DEFINITION: Reproducibility is the ability to repeat an experiment and obtain consistent results under specified conditions.
PURPOSE: Make experimental findings easier to verify and compare.
EXAMPLE: Recording model settings, datasets, and random seeds improves reproducibility."""
    },

    {
        "question": "What is a random seed?",
        "answer": """DEFINITION: A random seed is an initial value used to control a pseudorandom number generator.
PURPOSE: Make randomized computational processes more reproducible.
EXAMPLE: Setting the same seed can help reproduce a particular training run."""
    },

    {
        "question": "What is model capacity?",
        "answer": """DEFINITION: Model capacity is the ability of a model to represent complex patterns or functions.
PURPOSE: Describe how much complexity a model can potentially learn.
EXAMPLE: Increasing the number of trainable parameters can increase model capacity."""
    },

    {
        "question": "What is a trainable parameter?",
        "answer": """DEFINITION: A trainable parameter is a model parameter that is allowed to change during optimization.
PURPOSE: Store adaptations learned from training data.
EXAMPLE: LoRA parameters are trainable while the corresponding base model weights can remain frozen."""
    },

    {
        "question": "What is a frozen parameter?",
        "answer": """DEFINITION: A frozen parameter is a model parameter that is kept unchanged during training.
PURPOSE: Preserve existing model weights while other parameters are adapted.
EXAMPLE: LoRA fine-tuning commonly freezes the original weight matrices."""
    },

    {
        "question": "What is an output projection?",
        "answer": """DEFINITION: An output projection is a learned transformation applied to an intermediate representation before it is passed onward.
PURPOSE: Map combined information into the representation expected by the next computation.
EXAMPLE: Multi-head attention uses an output projection after combining attention-head outputs."""
    },

    {
        "question": "What is a linear layer?",
        "answer": """DEFINITION: A linear layer is a neural network operation that applies a learned linear transformation to input values.
PURPOSE: Transform representations between numerical spaces.
EXAMPLE: Attention query vectors can be created using a learned linear projection."""
    },

    {
        "question": "What is a matrix multiplication?",
        "answer": """DEFINITION: Matrix multiplication is a mathematical operation that combines matrices according to their rows and columns.
PURPOSE: Perform many linear transformations efficiently in neural networks.
EXAMPLE: A token representation can be multiplied by a weight matrix to produce a query vector."""
    },

    {
        "question": "What is a probability distribution?",
        "answer": """DEFINITION: A probability distribution assigns probabilities to possible outcomes.
PURPOSE: Represent uncertainty about which outcome may occur.
EXAMPLE: A language model can assign probabilities to all possible next tokens."""
    },

    {
        "question": "What is fine-tuning data?",
        "answer": """DEFINITION: Fine-tuning data is the collection of examples used to adapt a pretrained model.
PURPOSE: Teach the model task-specific patterns, formats, or domain information.
EXAMPLE: Question-and-answer pairs can be used as fine-tuning data for an instruction model."""
    },

    {
        "question": "What is instruction tuning?",
        "answer": """DEFINITION: Instruction tuning is fine-tuning a model on examples that pair instructions or questions with desired responses.
PURPOSE: Improve the model's ability to follow requested tasks and response formats.
EXAMPLE: A dataset can teach a model to answer every question using definition, purpose, and example fields."""
    },

    {
        "question": "What is a response format?",
        "answer": """DEFINITION: A response format is the specified structure used to organize a model's output.
PURPOSE: Make generated responses predictable and easier to process.
EXAMPLE: A response can contain DEFINITION, PURPOSE, and EXAMPLE sections."""
    },

    {
        "question": "What is a baseline?",
        "answer": """DEFINITION: A baseline is a reference configuration or result used for comparison with later experiments.
PURPOSE: Determine whether a change actually improves performance.
EXAMPLE: A LoRA model using rank 8 can serve as a baseline for comparison with rank 16."""
    },

    {
        "question": "What is an experiment?",
        "answer": """DEFINITION: An experiment is a controlled test designed to measure the effect of a change.
PURPOSE: Produce evidence about how a particular variable affects results.
EXAMPLE: Changing only LoRA rank while keeping other settings constant tests the effect of rank."""
    },

    {
        "question": "What is a controlled experiment?",
        "answer": """DEFINITION: A controlled experiment changes a selected variable while keeping other relevant conditions consistent.
PURPOSE: Make differences in results easier to attribute to the tested change.
EXAMPLE: Comparing LoRA rank 8 and rank 16 with the same dataset and learning rate is a controlled experiment."""
    },

    {
        "question": "What is model generalization error?",
        "answer": """DEFINITION: Generalization error is the difference between a model's predictions and desired outcomes on unseen data.
PURPOSE: Measure how well learned behavior transfers beyond training examples.
EXAMPLE: Validation loss can provide an estimate of generalization error during development."""
    },

    {
        "question": "What is a training objective?",
        "answer": """DEFINITION: A training objective is the quantity that an optimization process attempts to improve.
PURPOSE: Define what the model should learn during training.
EXAMPLE: Minimizing next-token cross-entropy loss is a common language-model training objective."""
    }
]