! Internal component-response capabilities, distinct from classifier tags (MIT).
module sklearn_mixture_protocol
 use sklearn_outlier_bridge,only:outlier_method_supported
 use sklearn_cluster,only:mean_shift,affinity_propagation
 use sklearn_kmeans_search,only:kmeans_supported
 use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
 use sklearn_transformer_protocol,only:dense_transformer
 implicit none
 private
 public::mixture_supported,component_predictor_supported,component_probability_supported
contains
 logical function mixture_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(gaussian_mixture);ok=.true.
  type is(bayesian_gaussian_mixture);ok=.true.
  end select
 end function
 recursive logical function component_probability_supported(model)result(ok)
  class(*),intent(in)::model
  ok=mixture_supported(model)
  select type(model)
  class is(dense_transformer)
   ok=model%bridge_kind()==0.and.model%bridge_supports('predict_proba')
  end select
 end function
 recursive logical function component_predictor_supported(model)result(ok)
  class(*),intent(in)::model
  ok=mixture_supported(model).or.kmeans_supported(model).or.outlier_method_supported(model,'predict')
  select type(model)
  type is(affinity_propagation);ok=.true.
  type is(mean_shift);ok=.true.
  class is(dense_transformer)
   ok=model%bridge_kind()==0.and.model%bridge_supports('component_predict')
  end select
 end function
end module
