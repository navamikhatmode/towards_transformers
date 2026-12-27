# -*- coding: utf-8 -*-
"""
## Question 1. (2 points) (coding) In order to apply tensor operations, we must ensure that the sentences in a given batch are of the same length. 
Thus, we must identify the longest sentence in a batch and pad others to be the same length. 
Implement the pad_sents function in utils.py, which shall produce these padded sentences.
"""

data = """
  Theme Park is a construction and management simulation video game developed by
  Bullfrog Productions and published by Electronic Arts in 1994.
  The game is the first installment in Bullfrog's Theme series and their Designer Series.
  The player designs and operates an amusement park, with the goal of making money and creating theme parks worldwide.
  Development took about a year and a half, with the team aiming for as much realism as possible.
  Certain features, including multiplayer, were dropped.

The game was released in June 1994 on numerous computer systems.
Theme Park received generally positive reviews and has been listed among the greatest video games ever made.
Critics praised its gameplay and humor, with minor criticism directed at the console ports' lack of save and mouse support.
In addition to the game selling 15 million units, it received several rereleases;
The game received a Japanese localisation (in addition to normal Japanese releases),
Shin Theme Park, released in 1997 for the Saturn and PlayStation, and remakes for the Nintendo DS (2007) and iOS (2011).
Theme Hospital is Bullfrog's thematic successor to the game, and two direct sequels followed:
Theme Park World (1999) and Theme Park Inc (2001).
    """

!pip install nltk

import nltk

from collections import Counter

from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punkt_tab')

# Tokenization of input sentences before padding -> using nltk
tokens = word_tokenize(data)
# Now building the vocabulary = collection of all unique tokens
vocab = {'<UNK>':0} #-> This is a dictionary of key=unique word and value=index
# Words converting to numbers
for token in Counter(tokens).keys():
  if token not in vocab.keys():
    vocab[token] = len(token)

def text_to_indices(sentence, vocab):
  numerical_sentence = []
  for word in sentence:
    if word in vocab:
      numerical_sentence.append(vocab[word])
    else:
      numerical_sentence.append(vocab['<UNK>'])
  return numerical_sentence

# Extracting sequences
input_sequences = data.split('\n')
input_tokenized_indiced = []
for sentence in input_sequences:
  input_tokenized_indiced.append(text_to_indices(word_tokenize(sentence.lower()), vocab))

input_tokenized_indiced[3]

max_len = max(len(seq) for seq in input_tokenized_indiced)

max_len

padded_sequences = []
value = 0
# By default assumed post padding
for sentence in input_tokenized_indiced:
  pad_length = max_len-len(sentence)
  pad_seq = [value]*pad_length
  sentence = sentence + pad_seq
  padded_sequences.append(sentence)

