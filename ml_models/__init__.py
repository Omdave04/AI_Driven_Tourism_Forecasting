# ml_models/__init__.py
# Clean imports for all 6 ML models

from ml_models.rf_regressor      import (train_rf_visitor, predict_visitors,
                                          predict_visitors_with_crowd, load_rf_visitor)

from ml_models.xgb_regressor     import (train_xgb_revenue, predict_revenue,
                                          load_xgb_revenue)

from ml_models.rf_classifier     import (train_rf_crowd, predict_crowd_level,
                                          predict_crowd_proba, load_rf_crowd,
                                          make_crowd_labels,
                                          CROWD_LABEL_MAP, CROWD_COLORS)

from ml_models.kmeans_clustering import (train_kmeans, predict_cluster,
                                          get_place_cluster, get_cluster_profile,
                                          cluster_hotel_price, load_kmeans,
                                          CLUSTER_NAMES, CLUSTER_COLORS)

from ml_models.isolation_forest  import (train_isolation_forest, check_anomaly,
                                          get_anomaly_summary, get_anomaly_df,
                                          load_isolation_forest)

from ml_models.cosine_similarity import (build_similarity_matrix, get_similar_places,
                                          get_nearby_places, compare_two_places,
                                          suggest_moderate_alternative,
                                          get_all_place_names, load_cosine)
