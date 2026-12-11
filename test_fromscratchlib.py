import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from fromscratchlib import ana, base, david
from fromscratchlib import mihnea as m


class LinearAlgebraTests(unittest.TestCase):
    def test_solve_and_least_squares(self):
        assert_allclose(base.solve([[2, 0], [0, 4]], [6, 8]), [3, 2])
        assert_allclose(base.least_squares([[1, 0], [0, 1], [1, 1]], [3, 2, 5]), [3, 2])
        singular = [[1, 1], [2, 2]]
        with self.assertRaises(np.linalg.LinAlgError):
            base.solve(singular, [2, 4])
        assert_allclose(base.least_squares(singular, [2, 4]), [1, 1])

    def test_covariance_and_eigenvalues(self):
        assert_allclose(base.covariance([[0], [2], [4]]), [[4]])
        with self.assertRaises(ValueError):
            base.covariance([[0]])
        assert_allclose(np.sort(base.eigenvalues([[0, -1], [1, 0]])), [-1j, 1j])

    def test_scores(self):
        truth, predicted = [1, 1, 1, 0], [1, 0, 0, 0]
        assert_allclose(base.accuracy_score(truth, predicted), 0.5)
        assert_allclose(base.precision_score(truth, predicted), 1)
        assert_allclose(base.recall_score(truth, predicted), 1 / 3)
        assert_allclose(base.f1_score(truth, predicted), 0.5)
        for score in (base.precision_score, base.recall_score, base.f1_score):
            assert_allclose(score(['no'], ['no'], pos_label='yes'), 0.0)
        assert_allclose(base.mean_squared_error([1, 3], [2, 1]), 2.5)

    def test_distances(self):
        assert_allclose(base.euclidean_distance([0, 0], [3, 4]), 5)
        assert_allclose(base.manhattan_distance([0, 0], [3, 4]), 7)
        assert_allclose(base.cosine_similarity([1, 0], [1, 1]), 1 / np.sqrt(2))
        assert_allclose(base.cosine_similarity([1, 0], [0, 0]), 0.0)


class ClusteringAndTreeTests(unittest.TestCase):
    def test_kmeans_converges_and_refits(self):
        X = [[0], [2], [10], [12]]
        model = m.KMeans().fit(X)
        assert_allclose(np.sort(model.cluster_centers_[:, 0]), [1, 11])
        self.assert_two_groups(model.predict([[-1], [3], [9], [13]]))
        labels = model.labels_.copy()
        model.fit([[3], [3]])
        assert_allclose(model.cluster_centers_, [[3], [3]])
        assert_array_equal(model.labels_, [0, 0])
        assert_array_equal(model.fit_predict(X), labels)

    def test_kmeans_labels_match_final_centers_at_iteration_limit(self):
        X = [[0], [2], [10], [12]]
        model = m.KMeans(max_iter=1)
        labels = model.fit_predict(X)
        assert_array_equal(labels, model.predict(X))
        self.assert_two_groups(labels)

    def assert_two_groups(self, labels):
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])

    def test_neighbors_resolve_distance_and_vote_ties(self):
        X, y = [[-1], [1]], ['z', 'a']
        assert_array_equal(m.KNeighborsClassifier(1).fit(X, y).predict([[0]]), ['z'])
        assert_array_equal(m.KNeighborsClassifier(2).fit(X, y).predict([[0]]), ['a'])

    def test_tree_can_split_xor_and_stops_at_depth_limit(self):
        X, y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]
        assert_array_equal(ana.DecisionTreeClassifier(2).fit(X, y).predict(X), y)
        assert_array_equal(ana.DecisionTreeClassifier(0).fit(X, y).predict(X), [0] * 4)

    def test_tree_without_a_split_predicts_majority(self):
        model = ana.DecisionTreeClassifier().fit([[1], [1], [1]], ['a', 'b', 'b'])
        assert_array_equal(model.predict([[0], [2]]), ['b', 'b'])

    def test_invalid_cluster_neighbor_and_depth_limits(self):
        X, y = [[0]], [0]
        for model in (m.KMeans(0), m.KMeans(2), m.KMeans(1, max_iter=0)):
            with self.subTest(model=vars(model)), self.assertRaises(ValueError):
                model.fit(X)
        for model in (m.KNeighborsClassifier(0), m.KNeighborsClassifier(2), ana.DecisionTreeClassifier(-1)):
            with self.subTest(model=vars(model)), self.assertRaises(ValueError):
                model.fit(X, y)


class RegressionTests(unittest.TestCase):
    def test_intercept_stays_unpenalized(self):
        X, y = [[-1, 8], [0, 8], [1, 8]], [1, 3, 5]
        for model, expected in (
            (m.LinearRegression(), 7),
            (david.Ridge(alpha=2), 5),
            (david.Lasso(alpha=1 / 3), 6),
            (david.Lasso(alpha=2), 3),
        ):
            with self.subTest(model=type(model).__name__, expected=expected):
                assert_allclose(model.fit(X, y).predict([[2, 8]]), [expected])

    def test_zero_penalties_with_collinear_features(self):
        for model in (david.Ridge(0), david.Lasso(0)):
            with self.subTest(model=type(model).__name__):
                assert_allclose(model.fit([[1, 1], [2, 2]], [2, 4]).predict([[3, 3]]), [6])

    def test_lasso_finishes_sweep_when_first_coefficient_does_not_change(self):
        X = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
        model = david.Lasso(alpha=1, max_iter=1).fit(X, [-2, 2, -2, 2])
        assert_allclose(model.predict([[1, 2]]), [2])

    def test_invalid_penalties_and_iteration_limit(self):
        for model in (david.Ridge(-1), david.Lasso(-1), david.Lasso(0, max_iter=0)):
            with self.subTest(model=vars(model)), self.assertRaises(ValueError):
                model.fit([[0]], [0])


class ClassifierTests(unittest.TestCase):
    def test_binary_predictions_and_probabilities(self):
        X = [[-2], [-1], [1], [2]]
        y = ['negative', 'negative', 'positive', 'positive']
        inputs = [[-3], [3]]
        logistic = david.LogisticRegression().fit(X, y)
        assert_array_equal(logistic.predict(inputs), ['negative', 'positive'])
        proba = logistic.predict_proba(inputs)
        assert_allclose(proba.sum(axis=1), [1, 1])
        assert_array_equal(logistic.classes_[proba.argmax(axis=1)], logistic.predict(inputs))
        assert_array_equal(m.Perceptron().fit(X, y).predict(inputs), ['negative', 'positive'])
        with np.errstate(over='raise'):
            assert_allclose(logistic.predict_proba([[-1e6], [1e6]]), [[1, 0], [0, 1]], atol=1e-15)

    def test_perceptron_returns_last_iterate_for_nonseparable_data(self):
        model = m.Perceptron(max_iter=1).fit([[0], [0]], ['negative', 'positive'])
        assert_array_equal(model.predict([[0]]), ['negative'])

    def test_binary_fit_resets_previous_state(self):
        for model_type in (david.LogisticRegression, m.Perceptron):
            with self.subTest(model=model_type.__name__):
                model = model_type(max_iter=1)
                model.fit([[-2], [-1], [1], [2]], [0, 0, 1, 1])
                model.fit([[0], [0]], [0, 1])
                assert_array_equal(model.predict([[-1], [1]]), [0, 0])

    def test_binary_class_count_and_iteration_limits(self):
        for model_type in (david.LogisticRegression, m.Perceptron):
            with self.subTest(model=model_type.__name__):
                with self.assertRaises(ValueError):
                    model_type().fit([[0]], [1])
                with self.assertRaises(ValueError):
                    model_type().fit([[0], [1], [2]], [0, 1, 2])
                with self.assertRaises(ValueError):
                    model_type(max_iter=0).fit([[0], [1]], [0, 1])

    def test_gaussian_nb_singletons_and_constant_features(self):
        model = ana.GaussianNB().fit([[-1, 7], [1, 7]], ['left', 'right'])
        assert_array_equal(model.predict([[-0.8, 7], [0.8, 7]]), ['left', 'right'])
        model.fit([[1], [1], [1]], ['rare', 'common', 'common'])
        assert_array_equal(model.predict([[1]]), ['common'])

    def test_gaussian_nb_multiclass_and_score_ties(self):
        model = ana.GaussianNB().fit([[-1], [1], [3]], ['a', 'b', 'c'])
        assert_array_equal(model.predict([[0], [1], [3]]), ['a', 'b', 'c'])


class TransformerTests(unittest.TestCase):
    def test_pca_projects_centered_and_held_out_data(self):
        model = m.PCA(1)
        scores = model.fit_transform([[0, 5], [2, 5], [4, 5]])
        assert_allclose(np.abs(scores), [[2], [0], [2]])
        assert_allclose(model.explained_variance_, [4])
        assert_allclose(np.abs(model.transform([[8, 5]])), [[6]])

    def test_pca_sorts_components_by_variance(self):
        model = m.PCA(2).fit([[-1, -2], [-1, 2], [1, -2], [1, 2]])
        assert_allclose(model.explained_variance_, [16 / 3, 4 / 3])
        assert_allclose(np.abs(model.transform([[0, 3], [3, 0]])), [[3, 0], [0, 3]])
        assert_allclose(np.abs(m.PCA(1).fit_transform([[0], [2]])), [[1], [1]])

    def test_pca_invalid_component_count_and_sample_count(self):
        for count, X in ((0, [[0], [1]]), (2, [[0], [1]]), (1, [[0, 1]])):
            with self.subTest(count=count, X=X), self.assertRaises(ValueError):
                m.PCA(count).fit(X)

    def test_counts_preserve_repeated_tokens_and_ignore_unseen_tokens(self):
        model = m.CountVectorizer()
        assert_array_equal(model.fit_transform(['Cat cat DOG', 'dog', '']), [[2, 1], [0, 1], [0, 0]])
        assert_array_equal(model.transform(['CAT fox', 'fox', 'cat!']), [[1, 0], [0, 0], [0, 0]])
        assert_array_equal(model.fit_transform(['x Y! x', 'y!']), [[2, 1], [0, 1]])

    def test_tfidf_counts_document_frequency_and_normalizes_rows(self):
        model = m.TfidfVectorizer()
        result = model.fit_transform(['Cat cat DOG', 'dog', ''])
        first = np.array([2 * (np.log(4 / 2) + 1), np.log(4 / 3) + 1])
        first /= np.linalg.norm(first)
        assert_allclose(result, [first, [0, 1], [0, 0]])
        assert_allclose(model.transform(['fox', 'cat cat']), [[0, 0], [1, 0]])

    def test_empty_and_blank_text_corpora(self):
        for model in (m.CountVectorizer(), m.TfidfVectorizer()):
            for corpus in ([], ['', '  ']):
                with self.subTest(model=type(model).__name__, corpus=corpus):
                    self.assertEqual(model.fit_transform(corpus).shape, (len(corpus), 0))
                    self.assertEqual(model.transform(['new word']).shape, (1, 0))


class GraphSearchTests(unittest.TestCase):
    def test_bfs_minimizes_edges_and_dfs_descends_first(self):
        graph = {'S': ['A', 'G'], 'A': ['S', 'B'], 'B': ['G']}
        self.assertEqual(ana.bfs(graph, 'S', 'G'), ['S', 'G'])
        self.assertEqual(ana.dfs(graph, 'S', 'G'), ['S', 'A', 'B', 'G'])

    def test_bfs_breaks_ties_in_neighbor_order(self):
        graph = {'S': ['B', 'A'], 'B': ['G'], 'A': ['G']}
        self.assertEqual(ana.bfs(graph, 'S', 'G'), ['S', 'B', 'G'])

    def test_astar_reopens_previously_expanded_nodes(self):
        graph = {'S': [('A', 3), ('B', 1)], 'B': [('A', 1)], 'A': [('G', 3)]}
        estimates = {'S': 0, 'A': 0, 'B': 4, 'G': 0}
        self.assertEqual(
            ana.astar(graph, 'S', 'G', lambda node, goal: estimates[node]),
            ['S', 'B', 'A', 'G'],
        )

    def test_astar_breaks_ties_without_comparing_nodes(self):
        graph = {'S': [(1, 1), ('B', 1)], 1: [('G', 1)], 'B': [('G', 1)]}
        self.assertEqual(ana.astar(graph, 'S', 'G', lambda node, goal: 0), ['S', 1, 'G'])

    def test_astar_rejects_encountered_negative_costs(self):
        with self.assertRaises(ValueError):
            ana.astar({'S': [('G', -1)]}, 'S', 'G', lambda node, goal: 0)

    def test_missing_endpoints_and_none_as_a_node(self):
        for search in (ana.bfs, ana.dfs):
            with self.subTest(search=search.__name__):
                self.assertEqual(search({}, None, None), [None])
                self.assertIsNone(search({}, 'S', 'G'))
                self.assertEqual(search({'S': [None], None: ['G']}, 'S', 'G'), ['S', None, 'G'])

        def zero(node, goal):
            return 0

        self.assertEqual(ana.astar({}, None, None, zero), [None])
        self.assertIsNone(ana.astar({}, 'S', 'G', zero))
        graph = {'S': [(None, 0)], None: [('S', 0), ('G', 1)]}
        self.assertEqual(ana.astar(graph, 'S', 'G', zero), ['S', None, 'G'])
