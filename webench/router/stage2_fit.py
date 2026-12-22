"""Fit the depth model with the same terms and features WebRouter uses to route.

Only this module imports the train extra. Import it when a depth build is requested, never during CLI startup.
"""

import warnings

from scipy.sparse import hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from web_router.routing.data_driven.stage2 import words_and_pairs
from web_router.routing.data_driven.stage2_features import featurize_stage2

from webench.errors import Stage2FitFailed
from webench.release import Stage2Release
from webench.router.stage2 import Stage2File
from webench.router.stage2_rows import WeightedRow


def fit_stage2(rows: tuple[WeightedRow, ...], config: Stage2Release) -> Stage2File:
    """Fit and verify one model. Invalid training data or a non-converged fit writes nothing."""
    labels = [row.research for row in rows]
    if len(set(labels)) != 2:
        raise Stage2FitFailed("the training rows must contain both research and non-research labels")
    queries = [row.query for row in rows]
    features = [list(featurize_stage2(query, config.features).values()) for query in queries]
    terms = TfidfVectorizer(analyzer=words_and_pairs, min_df=config.min_term_rows, sublinear_tf=True)
    onehot = OneHotEncoder(handle_unknown="ignore")
    try:
        text_matrix = terms.fit_transform(queries)
    except ValueError as error:
        raise Stage2FitFailed("no usable vocabulary; check the training queries and stage2.min_term_rows") from error
    matrix = hstack([text_matrix, onehot.fit_transform(features)]).tocsr()
    model = LogisticRegression(
        alpha=1 / config.regularization_c, max_iter=config.max_iterations, tol=config.tolerance, solver="lbfgs"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(matrix, labels, sample_weight=[row.weight for row in rows])
        except ConvergenceWarning as error:
            raise Stage2FitFailed(
                "the fit did not converge; check stage2.max_iterations and stage2.tolerance"
            ) from error
    coefficients = model.coef_[0]
    names = [
        f"{name}={value}" for name, values in zip(config.features, onehot.categories_, strict=True) for value in values
    ]
    result = Stage2File(
        features=list(config.features),
        intercept=float(model.intercept_[0]),
        onehot=dict(zip(names, map(float, coefficients[len(terms.vocabulary_) :]), strict=True)),
        terms={
            term: [float(terms.idf_[index]), float(coefficients[index])] for term, index in terms.vocabulary_.items()
        },
        threshold=config.threshold,
    )
    result.check(rows, model.predict_proba(matrix)[:, 1].tolist())
    return result
