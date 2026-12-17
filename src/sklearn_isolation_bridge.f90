! Compatibility exports for the original IsolationForest-only adapter.
module sklearn_isolation_bridge
 use sklearn_outlier_bridge,only:isolation_leaf=>outlier_leaf,outlier_supported, &
  fit_isolation_storage=>fit_outlier_storage,isolation_response=>outlier_response, &
  reset_isolation=>reset_outlier,set_isolation_parameter=>set_outlier_parameter
 implicit none
 public
end module
