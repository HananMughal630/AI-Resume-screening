"""
Advanced AI Resume Screener Training Pipeline
Author: AI Resume Screener Team
Description: Complete training pipeline with advanced techniques for high accuracy resume screening
"""

"""
Advanced AI Resume Screener Training Pipeline
Author: AI Resume Screener Team
Description: Complete training pipeline with advanced techniques for high accuracy resume screening
"""

import pandas as pd
import numpy as np
import re
import random
import os
from collections import Counter

# Machine Learning and Deep Learning imports
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import resample
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_extraction.text import TfidfVectorizer

# TensorFlow and Keras imports
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Embedding, GRU, LSTM, Dense, Dropout, Bidirectional, 
    Conv1D, GlobalMaxPooling1D, Input, Concatenate
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.utils import plot_model

# Word Embeddings
from gensim.models import Word2Vec

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

class AdvancedResumeScreener:
    """
    Advanced Resume Screening System using Deep Learning
    This class implements a comprehensive pipeline for training a high-accuracy resume classifier
    """
    
    def __init__(self, max_features=10000, max_len=200, embedding_dim=100):
        """
        Initialize the resume screener with configuration parameters
        
        Args:
            max_features (int): Maximum number of words in vocabulary
            max_len (int): Maximum sequence length for padding
            embedding_dim (int): Dimension of word embeddings
        """
        self.max_features = max_features
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        
        # Initialize components
        self.tokenizer = None
        self.word2vec_model = None
        self.embedding_matrix = None
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.history = None
        
        print("✅ Advanced Resume Screener Initialized")
        print(f"   Max Features: {max_features}")
        print(f"   Max Sequence Length: {max_len}")
        print(f"   Embedding Dimension: {embedding_dim}")

    # =========================================================================
    # STEP 1: DATA LOADING AND EXPLORATION
    # =========================================================================
    
    def load_and_explore_data(self, file_path):
        """
        STEP 1: Load dataset and perform exploratory data analysis
        
        Why this step matters:
        - Understand data distribution and quality
        - Identify potential issues early
        - Guide preprocessing decisions
        
        Args:
            file_path (str): Path to the CSV file
        """
        print("\n" + "="*60)
        print("STEP 1: DATA LOADING AND EXPLORATION")
        print("="*60)
        
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"❌ Data file not found: {file_path}")
        
        # Load data
        self.df = pd.read_csv(file_path)
        print(f"✅ Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        
        # Display basic information
        print("\n📊 Dataset Info:")
        print(f"   Columns: {list(self.df.columns)}")
        print(f"   Data Types:\n{self.df.dtypes.value_counts()}")
        
        # Identify text and label columns automatically
        self._identify_columns()
        
        # Combine text columns for processing
        self.df['combined_text'] = self.df[self.text_columns].astype(str).agg(' '.join, axis=1)
        
        # Prepare labels
        self._prepare_labels()
        
        # Exploratory Data Analysis
        self._perform_eda()
        
        return self.df
    
    def _identify_columns(self):
        """Automatically identify text and label columns"""
        # Common text column patterns in resume datasets
        text_patterns = ['resume', 'description', 'profile', 'skills', 'experience', 
                        'education', 'certification', 'name', 'job', 'role', 'text']
        
        # Common label column patterns
        label_patterns = ['label', 'target', 'decision', 'score', 'result', 'status', 'output']
        
        self.text_columns = []
        for col in self.df.columns:
            col_lower = col.lower()
            # Check if column contains text data and matches patterns
            if (self.df[col].dtype == 'object' and 
                any(pattern in col_lower for pattern in text_patterns)):
                self.text_columns.append(col)
        
        # If no specific text columns found, use all object columns
        if not self.text_columns:
            self.text_columns = self.df.select_dtypes(include=['object']).columns.tolist()
        
        # Identify label column
        self.label_column = None
        for col in self.df.columns:
            if any(pattern in col.lower() for pattern in label_patterns):
                self.label_column = col
                break
        
        # If no label column found, use the last column
        if self.label_column is None:
            self.label_column = self.df.columns[-1]
        
        print(f"📝 Text columns identified: {self.text_columns}")
        print(f"🏷️  Label column identified: {self.label_column}")

    def _prepare_labels(self):
        """Convert labels to binary format"""
        print("\n🔧 Preparing labels...")
        
        # Handle different label types
        if self.df[self.label_column].dtype == 'object':
            # Text labels
            unique_labels = self.df[self.label_column].unique()
            print(f"   Text labels found: {unique_labels}")
            
            if len(unique_labels) == 2:
                # Binary classification
                label_mapping = {unique_labels[0]: 0, unique_labels[1]: 1}
            else:
                # Multi-class: use top 2 most frequent classes
                top_classes = self.df[self.label_column].value_counts().index[:2]
                print(f"   Multiple classes detected. Using top 2: {top_classes}")
                self.df = self.df[self.df[self.label_column].isin(top_classes)]
                label_mapping = {top_classes[0]: 0, top_classes[1]: 1}
            
            self.df['label_binary'] = self.df[self.label_column].map(label_mapping)
        else:
            # Numeric labels
            unique_values = self.df[self.label_column].nunique()
            if unique_values > 2:
                # Convert to binary using median threshold
                threshold = self.df[self.label_column].median()
                self.df['label_binary'] = (self.df[self.label_column] > threshold).astype(int)
                print(f"   Numeric labels converted using threshold: {threshold}")
            else:
                self.df['label_binary'] = self.df[self.label_column]
        
        self.labels = self.df['label_binary'].values
        self.texts = self.df['combined_text'].tolist()
        
        print(f"✅ Labels prepared: {len(self.labels)} samples")
        print(f"   Class distribution: {Counter(self.labels)}")

    def _perform_eda(self):
        """Perform Exploratory Data Analysis"""
        print("\n📈 Performing Exploratory Data Analysis...")
        
        # Class distribution
        class_dist = Counter(self.labels)
        print(f"   Class Distribution: {class_dist}")
        
        # Text length analysis
        text_lengths = [len(text.split()) for text in self.texts]
        print(f"   Average text length: {np.mean(text_lengths):.1f} words")
        print(f"   Max text length: {max(text_lengths)} words")
        print(f"   Min text length: {min(text_lengths)} words")
        
        # Missing values
        missing_values = self.df[self.text_columns].isnull().sum().sum()
        print(f"   Missing values in text columns: {missing_values}")

    # =========================================================================
    # STEP 2: ADVANCED TEXT PREPROCESSING
    # =========================================================================
    
    def advanced_text_preprocessing(self, texts):
        """
        STEP 2: Advanced text preprocessing for resume data
        
        Why this step matters:
        - Clean noise from text data
        - Standardize formatting
        - Improve model performance by focusing on relevant information
        
        Args:
            texts (list): List of text documents
        """
        print("\n" + "="*60)
        print("STEP 2: ADVANCED TEXT PREPROCESSING")
        print("="*60)
        
        processed_texts = []
        
        for i, text in enumerate(texts):
            # Convert to lowercase (preserves meaning, reduces dimensionality)
            text = text.lower()
            
            # Remove special characters but keep important symbols
            # Keep: letters, numbers, spaces, # (for skills like C#), +, ., -
            text = re.sub(r'[^a-zA-Z0-9\s#\+\.\-]', ' ', text)
            
            # Remove extra whitespace (clean formatting)
            text = re.sub(r'\s+', ' ', text).strip()
            
            # Remove very short words (1-2 characters) except important ones
            words = text.split()
            filtered_words = []
            
            for word in words:
                if len(word) <= 2:
                    # Keep common short words that might be important in resumes
                    important_short_words = {
                        'ai', 'ml', 'it', 'c#', 'c++', 'r', 'js', 'qa', 'ui', 'ux',
                        'os', 'db', 'sql', 'no', 'id', 'hr', 'pr', 'ci', 'cd'
                    }
                    if word in important_short_words:
                        filtered_words.append(word)
                else:
                    filtered_words.append(word)
            
            text = ' '.join(filtered_words)
            processed_texts.append(text)
            
            # Progress tracking
            if (i + 1) % 1000 == 0:
                print(f"   Processed {i + 1} texts...")
        
        print(f"✅ Text preprocessing completed: {len(processed_texts)} texts processed")
        
        return processed_texts

    # =========================================================================
    # STEP 3: DATA BALANCING AND AUGMENTATION
    # =========================================================================
    
    def balance_and_augment_data(self, texts, labels, augmentation_factor=0.3):
        """
        STEP 3: Handle class imbalance and augment data
        
        Why this step matters:
        - Prevents model bias towards majority class
        - Increases dataset size and diversity
        - Improves model generalization
        
        Args:
            texts (list): List of text documents
            labels (array): Array of labels
            augmentation_factor (float): Percentage of data to augment
        """
        print("\n" + "="*60)
        print("STEP 3: DATA BALANCING AND AUGMENTATION")
        print("="*60)
        
        # Step 3.1: Balance classes
        balanced_texts, balanced_labels = self._balance_classes(texts, labels)
        
        # Step 3.2: Data augmentation
        augmented_texts, augmented_labels = self._augment_data(
            balanced_texts, balanced_labels, augmentation_factor
        )
        
        return augmented_texts, augmented_labels
    
    def _balance_classes(self, texts, labels):
        """Balance class distribution using resampling"""
        print("🔄 Balancing classes...")
        
        label_counts = Counter(labels)
        print(f"   Original distribution: {label_counts}")
        
        if len(label_counts) < 2:
            print("   ⚠️  Only one class found. Skipping balancing.")
            return texts, labels
        
        # Create temporary DataFrame for balancing
        temp_df = pd.DataFrame({'text': texts, 'label': labels})
        
        # Separate classes
        majority_class = max(label_counts, key=label_counts.get)
        minority_class = min(label_counts, key=label_counts.get)
        
        df_majority = temp_df[temp_df.label == majority_class]
        df_minority = temp_df[temp_df.label == minority_class]
        
        # Upsample minority class
        df_minority_upsampled = resample(
            df_minority,
            replace=True,  # Sample with replacement
            n_samples=len(df_majority),  # Match majority class size
            random_state=42  # For reproducible results
        )
        
        # Combine balanced data
        df_balanced = pd.concat([df_majority, df_minority_upsampled])
        balanced_texts = df_balanced['text'].tolist()
        balanced_labels = df_balanced['label'].values
        
        print(f"✅ Balanced distribution: {Counter(balanced_labels)}")
        
        return balanced_texts, balanced_labels
    
    def _augment_data(self, texts, labels, augmentation_factor):
        """Apply data augmentation techniques"""
        print("🔄 Applying data augmentation...")
        
        if len(texts) == 0:
            return texts, labels
        
        augmented_texts = []
        augmented_labels = []
        
        # Resume-specific synonym dictionary
        resume_synonyms = {
            'experienced': ['skilled', 'proficient', 'knowledgeable', 'practiced'],
            'developer': ['programmer', 'coder', 'software engineer', 'engineer'],
            'manager': ['supervisor', 'director', 'lead', 'head'],
            'analysis': ['analytics', 'evaluation', 'assessment', 'examination'],
            'project': ['initiative', 'undertaking', 'venture', 'assignment'],
            'team': ['group', 'squad', 'unit', 'crew'],
            'lead': ['guide', 'direct', 'manage', 'oversee'],
            'create': ['develop', 'build', 'design', 'construct'],
            'improve': ['enhance', 'optimize', 'refine', 'boost'],
            'manage': ['administer', 'coordinate', 'organize', 'supervise']
        }
        
        def synonym_replacement(text):
            """Replace words with synonyms"""
            words = text.split()
            if len(words) < 3:
                return text
            
            # Replace up to 2 words with synonyms
            num_replacements = min(2, len(words) // 4)
            for _ in range(num_replacements):
                idx = random.randint(0, len(words)-1)
                word = words[idx]
                if word in resume_synonyms:
                    words[idx] = random.choice(resume_synonyms[word])
            
            return " ".join(words)
        
        def random_deletion(text, deletion_prob=0.1):
            """Randomly delete words from text"""
            words = text.split()
            if len(words) < 2:
                return text
            
            # Keep words with probability (1 - deletion_prob)
            new_words = [word for word in words if random.random() > deletion_prob]
            
            # Ensure we don't return empty text
            if len(new_words) == 0:
                return " ".join(words[:1])
            
            return " ".join(new_words)
        
        def random_swap(text, num_swaps=1):
            """Randomly swap words in text"""
            words = text.split()
            if len(words) < 2:
                return text
            
            for _ in range(num_swaps):
                idx1, idx2 = random.sample(range(len(words)), 2)
                words[idx1], words[idx2] = words[idx2], words[idx1]
            
            return " ".join(words)
        
        # Determine how many samples to augment
        num_to_augment = int(len(texts) * augmentation_factor)
        indices_to_augment = random.sample(range(len(texts)), num_to_augment)
        
        print(f"   Augmenting {num_to_augment} samples...")
        
        for idx in indices_to_augment:
            original_text = texts[idx]
            original_label = labels[idx]
            
            # Apply different augmentation techniques
            augmented_texts.append(synonym_replacement(original_text))
            augmented_labels.append(original_label)
            
            augmented_texts.append(random_deletion(original_text))
            augmented_labels.append(original_label)
            
            augmented_texts.append(random_swap(original_text))
            augmented_labels.append(original_label)
        
        # Combine original and augmented data
        all_texts = texts + augmented_texts
        all_labels = np.concatenate([labels, augmented_labels])
        
        print(f"✅ After augmentation: {len(all_texts)} total samples")
        print(f"   Augmented distribution: {Counter(all_labels)}")
        
        return all_texts, all_labels

    # =========================================================================
    # STEP 4: FEATURE ENGINEERING AND EMBEDDINGS
    # =========================================================================
    
    def create_advanced_features(self, texts):
        """
        STEP 4: Create advanced features and word embeddings
        
        Why this step matters:
        - Word2Vec captures semantic meaning of words
        - TF-IDF identifies important keywords
        - Structured features provide additional signals
        
        Args:
            texts (list): List of processed text documents
        """
        print("\n" + "="*60)
        print("STEP 4: FEATURE ENGINEERING AND EMBEDDINGS")
        print("="*60)
        
        # Step 4.1: Tokenization and sequencing
        print("🔤 Tokenizing texts...")
        self.tokenizer = Tokenizer(num_words=self.max_features, oov_token="<OOV>")
        self.tokenizer.fit_on_texts(texts)
        
        sequences = self.tokenizer.texts_to_sequences(texts)
        self.padded_sequences = pad_sequences(
            sequences, 
            maxlen=self.max_len, 
            padding="post", 
            truncating="post"
        )
        
        # Step 4.2: Train Word2Vec embeddings
        print("🧠 Training Word2Vec embeddings...")
        sentences = [text.split() for text in texts]
        self.word2vec_model = Word2Vec(
            sentences, 
            vector_size=self.embedding_dim, 
            window=5, 
            min_count=1, 
            workers=4, 
            sg=1  # Use skip-gram
        )
        
        # Step 4.3: Create embedding matrix
        print("🏗️ Creating embedding matrix...")
        vocab_size = min(self.max_features, len(self.tokenizer.word_index) + 1)
        self.embedding_matrix = np.zeros((vocab_size, self.embedding_dim))
        
        for word, i in self.tokenizer.word_index.items():
            if i < self.max_features:
                if word in self.word2vec_model.wv:
                    self.embedding_matrix[i] = self.word2vec_model.wv[word]
                else:
                    # Initialize OOV words with random values
                    self.embedding_matrix[i] = np.random.normal(
                        scale=0.6, 
                        size=(self.embedding_dim,)
                    )
        
        # Step 4.4: Create structured features
        print("📊 Creating structured features...")
        self.structured_features = self._extract_structured_features(texts)
        
        print("✅ Feature engineering completed")
        print(f"   Vocabulary size: {vocab_size}")
        print(f"   Embedding matrix shape: {self.embedding_matrix.shape}")
        print(f"   Structured features shape: {self.structured_features.shape}")
    
    def _extract_structured_features(self, texts):
        """Extract resume-specific structured features"""
        features_list = []
        
        for text in texts:
            features = {}
            
            # Text statistics
            features['word_count'] = len(text.split())
            features['char_count'] = len(text)
            features['avg_word_length'] = features['char_count'] / max(features['word_count'], 1)
            
            # Resume-specific content indicators
            # Experience indicators
            exp_patterns = [
                r'\b(\d+)\s*years?\b', r'\b(\d+)\+?\s*years?\b', 
                r'\bexperience\b', r'\bexperienced\b', r'\bexp\.?\b'
            ]
            features['experience_score'] = sum(
                len(re.findall(pattern, text, re.IGNORECASE)) 
                for pattern in exp_patterns
            )
            
            # Education indicators
            education_keywords = [
                'bachelor', 'master', 'phd', 'degree', 'university', 'college',
                'bs', 'ms', 'ba', 'ma', 'bsc', 'msc', 'bachelor\'s', 'master\'s'
            ]
            features['education_score'] = sum(
                1 for keyword in education_keywords 
                if keyword in text.lower()
            )
            
            # Technical skills density
            technical_skills = [
                'python', 'java', 'javascript', 'sql', 'machine learning', 'deep learning',
                'ai', 'tensorflow', 'pytorch', 'scikit', 'docker', 'kubernetes', 'aws',
                'react', 'node', 'django', 'flask', 'git', 'linux', 'api', 'cloud'
            ]
            features['technical_skills_count'] = sum(
                1 for skill in technical_skills 
                if skill in text.lower()
            )
            
            # Professional indicators
            professional_keywords = [
                'managed', 'led', 'developed', 'created', 'implemented', 'optimized',
                'improved', 'increased', 'reduced', 'saved', 'achieved', 'delivered'
            ]
            features['professional_score'] = sum(
                1 for keyword in professional_keywords 
                if keyword in text.lower()
            )
            
            # Certification indicators
            cert_keywords = ['certified', 'certification', 'certificate', 'licensed']
            features['certification_count'] = sum(
                1 for keyword in cert_keywords 
                if keyword in text.lower()
            )
            
            features_list.append(list(features.values()))
        
        return np.array(features_list)

    # =========================================================================
    # STEP 5: ADVANCED MODEL ARCHITECTURE
    # =========================================================================
    
    def build_advanced_model(self):
        """
        STEP 5: Build advanced neural network architecture
        
        Why this architecture matters:
        - Bidirectional GRU: Understands context from both directions
        - CNN layers: Capture local patterns and features
        - Multiple dense layers: Learn complex representations
        - Dropout: Prevents overfitting
        """
        print("\n" + "="*60)
        print("STEP 5: BUILDING ADVANCED MODEL ARCHITECTURE")
        print("="*60)
        
        vocab_size = min(self.max_features, len(self.tokenizer.word_index) + 1)
        
        # Build a hybrid CNN + GRU model
        model = Sequential([
            # Embedding Layer (Transfer Learning from Word2Vec)
            Embedding(
                input_dim=vocab_size,
                output_dim=self.embedding_dim,
                weights=[self.embedding_matrix],
                input_length=self.max_len,
                trainable=True  # Fine-tune during training
            ),
            
            # Convolutional Layers for local feature extraction
            Conv1D(128, 5, activation='relu', padding='same'),
            Conv1D(64, 3, activation='relu', padding='same'),
            
            # Bidirectional GRU for sequence understanding
            Bidirectional(GRU(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
            Bidirectional(GRU(64, dropout=0.2, recurrent_dropout=0.2)),
            
            # Deep Classifier
            Dense(256, activation='relu'),
            Dropout(0.5),  # Regularization
            Dense(128, activation='relu'),
            Dropout(0.4),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            
            # Output Layer
            Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        # Compile model with advanced optimizer
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        
        print("✅ Advanced model built and compiled")
        print("   Architecture: CNN → Bidirectional GRU → Deep Classifier")
        model.summary()
        
        return model

    # =========================================================================
    # STEP 6: ADVANCED TRAINING STRATEGIES
    # =========================================================================
    
    def train_advanced_model(self, validation_split=0.2, epochs=30, batch_size=32):
        """
        STEP 6: Train model with advanced strategies
        
        Why these strategies matter:
        - Early Stopping: Prevents overfitting
        - Learning Rate Scheduling: Improves convergence
        - Class Weights: Handles imbalanced data
        - Checkpointing: Saves best model
        """
        print("\n" + "="*60)
        print("STEP 6: ADVANCED TRAINING STRATEGIES")
        print("="*60)
        
        # Prepare data
        X = self.padded_sequences
        y = self.labels
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=validation_split, 
            random_state=42, 
            stratify=y
        )
        
        print(f"📊 Training set: {X_train.shape[0]} samples")
        print(f"📊 Validation set: {X_val.shape[0]} samples")
        
        # Calculate class weights for imbalanced data
        class_weights = compute_class_weight(
            'balanced', 
            classes=np.unique(y_train), 
            y=y_train
        )
        class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
        print(f"⚖️  Class weights: {class_weight_dict}")
        
        # Advanced callbacks
        callbacks = [
            # Stop training when validation loss stops improving
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            # Reduce learning rate when learning plateaus
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            # Save the best model
            ModelCheckpoint(
                'best_resume_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print("🚀 Starting model training...")
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1,
            shuffle=True
        )
        
        print("✅ Model training completed")
        
        return self.history

    # =========================================================================
    # STEP 7: COMPREHENSIVE EVALUATION
    # =========================================================================
    
    def comprehensive_evaluation(self, test_size=0.2):
        """
        STEP 7: Comprehensive model evaluation
        
        Why comprehensive evaluation matters:
        - Understand model performance across metrics
        - Identify strengths and weaknesses
        - Provide insights for improvement
        """
        print("\n" + "="*60)
        print("STEP 7: COMPREHENSIVE MODEL EVALUATION")
        print("="*60)
        
        # Split data for final evaluation
        X_train, X_test, y_train, y_test = train_test_split(
            self.padded_sequences, 
            self.labels, 
            test_size=test_size, 
            random_state=42, 
            stratify=self.labels
        )
        
        # Predictions
        y_pred_proba = self.model.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print("📈 Performance Metrics:")
        print(f"   Accuracy: {accuracy:.4f}")
        print("\n📋 Detailed Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        self._plot_confusion_matrix(cm)
        
        # Training History
        self._plot_training_history()
        
        # Error Analysis
        self._analyze_errors(X_test, y_test, y_pred, y_pred_proba)
        
        return accuracy, y_pred, y_pred_proba
    
    def _plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Predicted 0', 'Predicted 1'],
                   yticklabels=['Actual 0', 'Actual 1'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _analyze_errors(self, X_test, y_test, y_pred, y_pred_proba):
        """Analyze prediction errors"""
        errors = []
        
        for i, (true, pred, prob) in enumerate(zip(y_test, y_pred, y_pred_proba)):
            if true != pred:
                confidence = prob[0] if pred == 1 else 1 - prob[0]
                error_type = 'False Positive' if (true == 0 and pred == 1) else 'False Negative'
                errors.append({
                    'index': i,
                    'true_label': true,
                    'predicted_label': pred,
                    'confidence': confidence,
                    'error_type': error_type
                })
        
        if errors:
            error_df = pd.DataFrame(errors)
            print(f"\n🔍 Error Analysis:")
            print(f"   Total errors: {len(error_df)}")
            print(f"   False Positives: {len(error_df[error_df['error_type'] == 'False Positive'])}")
            print(f"   False Negatives: {len(error_df[error_df['error_type'] == 'False Negative'])}")
            print(f"   Average confidence on errors: {error_df['confidence'].mean():.3f}")
        else:
            print("\n🎉 No errors found!")

    # =========================================================================
    # STEP 8: MODEL DEPLOYMENT PREPARATION
    # =========================================================================
    
    def save_model(self, model_path='resume_screener_model.h5'):
        """
        STEP 8: Save model and components for deployment
        
        Why proper saving matters:
        - Enables model reuse without retraining
        - Facilitates deployment to production
        - Preserves all preprocessing components
        """
        print("\n" + "="*60)
        print("STEP 8: MODEL DEPLOYMENT PREPARATION")
        print("="*60)
        
        # Save the trained model
        self.model.save(model_path)
        print(f"✅ Model saved: {model_path}")
        
        # Save tokenizer
        import pickle
        with open('tokenizer.pkl', 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print("✅ Tokenizer saved: tokenizer.pkl")
        
        # Save Word2Vec model
        self.word2vec_model.save('word2vec_model.model')
        print("✅ Word2Vec model saved: word2vec_model.model")
        
        # Save configuration
        config = {
            'max_features': self.max_features,
            'max_len': self.max_len,
            'embedding_dim': self.embedding_dim
        }
        with open('model_config.pkl', 'wb') as f:
            pickle.dump(config, f)
        print("✅ Model configuration saved: model_config.pkl")
        
        print("\n🎉 All model components saved successfully!")
        print("   You can now use the model for predictions on new resumes.")

    # =========================================================================
    # MAIN TRAINING PIPELINE
    # =========================================================================
    
    def run_training_pipeline(self, data_path):
        """
        Execute the complete training pipeline
        
        Args:
            data_path (str): Path to the dataset CSV file
        """
        print("🚀 STARTING ADVANCED RESUME SCREENER TRAINING PIPELINE")
        print("="*70)
        
        try:
            # Step 1: Data Loading and Exploration
            df = self.load_and_explore_data(data_path)
            
            # Step 2: Text Preprocessing
            processed_texts = self.advanced_text_preprocessing(self.texts)
            
            # Step 3: Data Balancing and Augmentation
            balanced_texts, balanced_labels = self.balance_and_augment_data(
                processed_texts, self.labels
            )
            self.texts = balanced_texts
            self.labels = balanced_labels
            
            # Step 4: Feature Engineering
            self.create_advanced_features(self.texts)
            
            # Step 5: Model Building
            self.build_advanced_model()
            
            # Step 6: Model Training
            self.train_advanced_model(epochs=10, batch_size=32)
            
            # Step 7: Evaluation
            accuracy, y_pred, y_pred_proba = self.comprehensive_evaluation()
            
            # Step 8: Save Model
            self.save_model()
            
            print("\n" + "="*70)
            print("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            print(f"📊 Final Model Accuracy: {accuracy:.4f}")
            print("="*70)
            
            return accuracy
            
        except Exception as e:
            print(f"❌ Error in training pipeline: {str(e)}")
            raise

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    """
    Main execution block for training the resume screener
    """
    
    # Initialize the advanced resume screener
    screener = AdvancedResumeScreener(
        max_features=10000,
        max_len=200,
        embedding_dim=100
    )
    
    # Run the complete training pipeline
    data_file_path = "data/AI_Resume_Screening.csv"  # Update this path
    
    try:
        final_accuracy = screener.run_training_pipeline(data_file_path)
        
        print(f"\n📋 TRAINING SUMMARY:")
        print(f"   • Final Accuracy: {final_accuracy:.4f}")
        print(f"   • Model Saved: resume_screener_model.h5")
        print(f"   • Training History: training_history.png")
        print(f"   • Confusion Matrix: confusion_matrix.png")
        print(f"   • Next Step: Use the model for predicting new resumes!")
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        print("💡 Troubleshooting tips:")
        print("   • Check if the data file exists and path is correct")
        print("   • Verify the CSV file has the expected columns")
        print("   • Ensure you have sufficient memory for training")
        print("   • Check that all required packages are installed")