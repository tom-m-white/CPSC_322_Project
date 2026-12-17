from mysklearn import myutils as ut
from mysklearn import myevaluation
import numpy as np

class MyDecisionTreeClassifier:
    """Represents a decision tree classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self,F=None,random_state=None):
        """Initializer for MyDecisionTreeClassifier.
        """
        self.X_train = None
        self.y_train = None
        self.tree = None
        self.thresholds = {}
        if random_state is not None:
            self.random_state = random_state
        if random_state == None:
            self.random_state = 0

        self.rng = np.random.RandomState(self.random_state)
            
        if F is not None:
            self.F = F
        if F is None:
            self.F = 2

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).
        """
        self.thresholds = {}
        self.node_count = 0
        header = [f"att{i}" for i in range(len(X_train[0]))]
        available_attributes = header.copy()
        self.X_train = X_train
        self.y_train = y_train
        train = [X_train[i] + [y_train[i]] for i in range(len(X_train))]

        tree = self.tdidt(train, available_attributes,header)
        print(tree)
        self.tree = tree
        
 
    
    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        predictions = []
        train = [self.X_train[i] + [self.y_train[i]] for i in range(len(self.X_train))]

        for i in X_test:
            predictions += [self.tdidt_predict(self.tree,i,[f"att{i}" for i in range(len(X_test[0]))],train)]

        return predictions # TODO: fix this

    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).
        """
        for j in self.get_rules(self.tree, attribute_names, class_name, []):
            print(j)

        
        pass # TODO: fix this
    def select_attribute(self,instances, attributes_old,header):
    # TODO: implement the general Enew algorithm for attribute selection
    # for each available attribute
    #     for each value in the attribute's domain
    #          calculate the entropy for the value's partition
    #     calculate the weighted average for the parition entropies
    # select that attribute with the smallest Enew entropy
        # for now, select an attribute randomly
        entropy_lowest = float("inf")
        attribute = None
        best_threshold = None

        if len(attributes_old) == 0:
            return None, None

        if self.F is not None and self.F < len(attributes_old):
            attributes = self.rng.choice(
                attributes_old, self.F, replace=False
            ).tolist()
        else:
            attributes = attributes_old.copy()

        for i in attributes:
            att_index = header.index(i)

            if isinstance(instances[0][att_index], (int, float)):
                thresholds = self.get_thresholds(instances, i, header)

                for threshold in thresholds:
                    left = [
                        row for row in instances
                        if row[att_index] <= threshold
                    ]

                    right = [
                        row for row in instances
                        if row[att_index] > threshold
                    ]

                    e_new = (
                        len(left) / len(instances) * self.calculate_entropy(left)
                        + len(right) / len(instances) * self.calculate_entropy(right))

                    if e_new < entropy_lowest:
                        entropy_lowest = e_new
                        attribute = i
                        best_threshold = threshold

            else:
                partitions = self.partition_instances(instances, i, header)
                e_new = 0

                for partition in partitions.values():
                    if len(partition) == 0:
                        continue

                    e = self.calculate_entropy(partition)
                    w = len(partition) / len(instances)
                    e_new += w * e

                if e_new < entropy_lowest:
                    entropy_lowest = e_new
                    attribute = i
                    best_threshold = None

        return attribute, best_threshold
    
    def calculate_entropy(self, instances):
        labels = [row[-1] for row in instances]
        entropy = 0

        for label in set(labels):
            p = labels.count(label) / len(labels)
            entropy -= p * np.log2(p)

        return entropy
    def get_thresholds(self,instances, attribute, header, num_bins=2):
        att_index = header.index(attribute)
        values = sorted(set(instance[att_index] for instance in instances))

        thresholds = [
            (values[i] + values[i + 1]) / 2
            for i in range(len(values) - 1)
        ]

        return thresholds

    def partition_instances(self,instances, attribute, header,threshold=None):
        # this is group by attribute domain (not values of attribute in instances)
        # Returns a dictionary: {attribute_value: [instances]}
        att_index = header.index(attribute)
        if isinstance(instances[0][att_index], (int, float)):

            # # Choose a threshold
            # threshold = self.get_thresholds(instances,attribute,header,2)[0]

            partitions = {
                "<=": [],
                ">": []
            }

            for instance in instances:
                if instance[att_index] <= threshold:
                    partitions["<="].append(instance)
                else:
                    partitions[">"].append(instance)

            return partitions
        
    
        att_domain = [u for u in ut.get_frequencies(instances,header,attribute)]
        

        partitions = {}
        for att_value in att_domain: # "Junior" -> "Mid" -> "Senior"
            partitions[att_value] = []
            for instance in instances:
                if instance[att_index] == att_value:
                    partitions[att_value].append(instance)

        return partitions

    def all_same_class(self,instances):
        # get the class label of the first instance.
        first_class = instances[0][-1]
        for instance in instances:
            # if any label differs, return False immediately.
            if instance[-1] != first_class:
                return False
            
        # if the loop completes without finding differences, return True.
        return True 

    def tdidt(self,current_instances, available_attributes,header):
        
        #    Recursively building a decision tree using the TDIDT algorithm.

        #     1. Select the best attribute to split on and create an "Attribute" node.
        #     2. For each value of the selected attribute:
        #         a. Create a "Value" subtree.
        #         b. If all instances in this partition have the same class:
        #             - Append a "Leaf" node
        #         c. If there are no more attributes to select:
        #             - Append a "Leaf" node (handle clash w/majority vote leaf node)
        #         d. If the partition is empty:
        #             - Append a "Leaf" node (backtrack and replace attribute node with majority vote leaf node)
        #         e. Otherwise:
        #             - Recursively build another "Attribute" subtree for this partition
        #               and append it to the "Value" subtree.
        #     3. Append each "Value" subtree to the current "Attribute" node.
        #     4. Return the current tree (nested list structure).

        

        # print("available attributes:", available_attributes)
        
        # select an attribute to split on
        
        split_attribute, threshold = self.select_attribute(current_instances, available_attributes,header)
        # print("splitting on:", split_attribute)
        available_attributes.remove(split_attribute) # can't split on this attribute again in this subtree
        self.thresholds[split_attribute] = threshold
        tree = ["Attribute", split_attribute]

        # group data by attribute domains (creates pairwise disjoint partitions)
        partitions = self.partition_instances(current_instances, split_attribute,header,threshold)
        # print("partitions:", partitions)
        
        # for each partition, repeat unless one of the following occurs (base case)
        for att_value in sorted(partitions.keys()): # process in alphabetical order
            att_partition = partitions[att_value]
            value_subtree = ["Value", att_value]

            #    CASE 1: all class labels of the partition are the same
            # => make a leaf node
            if len(att_partition) > 0 and self.all_same_class(att_partition):
                # print("CASE 1")
                class_label = att_partition[0][-1]
                leaf = ["Leaf", class_label, len(att_partition), len(current_instances)]

                value_subtree.append(leaf)
            #    CASE 2: no more attributes to select (clash)
            # => handle clash w/majority vote leaf node
            elif len(att_partition) > 0 and len(available_attributes) == 0:
                # print("CASE 2")
                class_label = self.majority_vote(att_partition)
                leaf = ["Leaf", class_label, len(att_partition), len(current_instances)]
                value_subtree.append(leaf)
            #    CASE 3: no more instances to partition (empty partition)
            # => backtrack and replace attribute node with majority vote leaf node
            elif len(att_partition) == 0:
                # print("CASE 3")

                class_label = self.majority_vote(current_instances)
                leaf = ["Leaf", class_label, 0, len(current_instances)]

                value_subtree.append(leaf)
            else:
                # none of base cases were true, recurse!!
                subtree = self.tdidt(att_partition, available_attributes.copy(),header)
                value_subtree.append(subtree)
                # TODO: append subtree to value_subtree and value_subtree to tree appropriately
            tree.append(value_subtree)
        return tree


    def tdidt_predict(self,tree, instance, header, train_instances):
        data_type = tree[0]

        # Base case: if this is a leaf, just return its class label
        if data_type == "Leaf":
            label = tree[1]
            return label
        
        # Recursive case:if we are here, this is an Attribute node
        attribute_name = tree[1]
        attribute_index = header.index(attribute_name)
        instance_value = instance[attribute_index]
        threshold = self.thresholds[attribute_name]
        # Look for the matching value node
        if threshold is not None:
            if instance_value <= threshold:
                branch = tree[2]  # <= branch
                new_train_instances = [row for row in train_instances if row[attribute_index] <= threshold]
            else:
                branch = tree[3]  # > branch
                new_train_instances = [row for row in train_instances if row[attribute_index] > threshold]

            return self.tdidt_predict(branch[2], instance, header, new_train_instances)
        else:

            for values in tree[2:]:
                value = values[1]
                subtree = values[2]
                if instance_value == value:
                    new_train_instances = [row for row in train_instances if row[attribute_index] == value]
                    return self.tdidt_predict(subtree, instance, header, new_train_instances)
            
        return self.majority_vote(train_instances)

    def majority_vote(self,current_instances):
        col = [i[-1] for i in current_instances]
        counts = ut.get_frequencies(None,None,None,col)
        count_max = max(counts.values())
        for label in sorted(counts):
            if counts[label] == count_max:
                return label


    def get_rules(self,tree, attribute_names, class_name, conditions):
        rules = []

        # Base case: reached a leaf
        if tree[0] == "Leaf":
            class_label = tree[1]

            if len(conditions) == 0:
                rule = f"then {class_name} = {class_label}"
            else:
                rule = "If " + " and ".join(conditions)
                rule += f", then {class_name} = {class_label}"

            return [rule]

        # Recursive case: attribute node
        attribute = tree[1]
        attribute_index = int(attribute[3:])

        if attribute_names is not None:
            attribute = attribute_names[attribute_index]

        for value_branch in tree[2:]:
            value = value_branch[1]
            subtree = value_branch[2]

            condition = f"{attribute} == {value}"

            rules += self.get_rules(subtree,attribute_names,class_name,conditions + [condition])

        return rules
    # BONUS method
    # def visualize_tree(self, dot_fname, pdf_fname, attribute_names=None):
    #     """BONUS: Visualizes a tree via the open source Graphviz graph visualization package and
    #     its DOT graph language (produces .dot and .pdf files).

    #     Args:
    #         dot_fname(str): The name of the .dot output file.
    #         pdf_fname(str): The name of the .pdf output file generated from the .dot file.
    #         attribute_names(list of str or None): A list of attribute names to use in the decision rules
    #             (None if a list is not provided and the default attribute names based on indexes
    #             (e.g. "att0", "att1", ...) should be used).

    #     Notes:
    #         Graphviz: https://graphviz.org/
    #         DOT language: https://graphviz.org/doc/info/lang.html
    #         You will need to install graphviz in the Docker container as shown in class to complete this method.
    #     """
    #     pass # TODO: (BONUS) fix this

class MyRandomForestClassifier:
    def __init__(self,N=None,M=None,F=None,random_state=None):

        if N == None:
            self.N = 100
        if F == None:
            self.F = 2
        if N is not None:
            self.N = N
        if F is not None:
            self.F = F
        if M == None:
            self.M = 10
        else:
            self.M = M
        if random_state == None:

            self.random_state = 0
        else:
            self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        self.trees = []
        self.accuracies = []
           
        self.selected_indices_ = []
        self.oob_scores_ = []
    def fit(self,X_train,Y_train):
        random_state = self.random_state 
        self.trees = []
        self.accuracies = []
        self.trees_and_accuracies = []
        self.selected_indices_ = []
        self.oob_scores_ = []
        self.classes_ = np.unique(Y_train)
        accuracies = []
        for i in range(self.N):
            seed = None if random_state is None else random_state + i
            x_train, x_test, y_train, y_test = myevaluation.bootstrap_sample(X_train,Y_train, random_state=seed)
            tree = MyDecisionTreeClassifier(self.F,random_state=seed)
            tree.fit(x_train, y_train)

            
            if len(x_test) == 0:
                accuracy = 0
            else:
                y_pred = tree.predict(x_test)

                accuracy = myevaluation.accuracy_score(y_test, y_pred)
            accuracies += [accuracy]
            avg_accuracy = sum(accuracies) / len(accuracies)
            error = 1 - avg_accuracy
            self.oob_scores_ += [accuracy]
            self.trees_and_accuracies += [(tree,accuracy)]

        for i in range(self.M):
            top_tree_accuracy = -1
            for j in range(len(self.trees_and_accuracies)):

                if self.trees_and_accuracies[j][1] > top_tree_accuracy:
                    top_tree_accuracy = self.trees_and_accuracies[j][1]
                    top_tree_index = j
               
            self.trees += [self.trees_and_accuracies[top_tree_index][0]]
            self.accuracies += [self.trees_and_accuracies[top_tree_index][1]]
            self.selected_indices_ += [top_tree_index]
            self.trees_and_accuracies.pop(top_tree_index)      

    def predict_probability(self, X_test):
        probabilities = []

        for instance in X_test:
            votes = []

            for tree in self.trees:
                votes.append(tree.predict([instance])[0])

            row = []

            for label in self.classes_:
                row.append(votes.count(label) / len(votes))

            probabilities.append(row)

        return np.array(probabilities)

    def predict(self, X_test):
        predictions = []

        for instance in X_test:
            votes = []

            for tree in self.trees:
                votes.append(tree.predict([instance])[0])

            frequencies = {}
            for label in self.classes_:
                frequencies[label] = votes.count(label)

            predictions.append(max(self.classes_, key=lambda label: frequencies[label]))

        return predictions