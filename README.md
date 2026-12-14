# Computational Olfaction: Predicting Smell with AI

Computational olfaction is the use of computers and machine learning to predict how a molecule smells from its chemical structure. Instead of asking people to smell every new molecule, a model learns from molecules whose odours are already known and then predicts the odour of new ones. This helps fields such as perfumery, food and flavour design, and the search for new fragrance ingredients.

This repository contains two implementations that predict whether a molecule is described as FRUITY, using 8 simple molecular descriptors from the public dataset of Suh, Hong and Park (2025). The `historic_rf` folder holds the historic approach, a Random Forest, and the `recent_tabicl` folder holds the recent approach, the TabICLv2 tabular foundation model. Both are tested on the same molecules so that the old and new methods can be compared fairly.
