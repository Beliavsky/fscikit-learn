program test_radius_algorithms
 use sklearn_common,only:dp,require
 use sklearn_neighbors,only:radius_neighbors_classifier,radius_neighbors_regressor,radius_neighbor_row,radius_neighbors_graph
 use sklearn_distance_metrics,only:get_metric
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,search_pairwise
 use sklearn_feature_composition,only:clone_model
 use sklearn_imputer_estimators,only:clone_imputer_estimator
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(radius_neighbors_classifier)::c
 type(radius_neighbors_regressor)::r
 type(neighbor_metric_parameters)::params
 type(parameter_set)::settings
 type(csr_matrix)::g
 type(radius_neighbor_row),allocatable::rows(:)
 class(*),allocatable::fresh
 real(dp)::x(12,2),q(3,2),y(12)
 real(dp),allocatable::prob(:,:),prediction(:)
 integer::labels(12),i
 character(32)::guard
 do i=1,12
  x(i,:)=[real(i,dp),real(i*i,dp)/50];labels(i)=merge(5,-4,i>6);y(i)=2*i
 end do
 q=x([2,7,11],:);c%radius=0;r%radius=0;c%outlier_mode='most_frequent'
 allocate(settings%items(1));settings%items(1)%name='algorithm';settings%items(1)%value=param('kd_tree')
 call set_search_params(c,settings);call set_search_params(r,settings)
 c%leaf_size=2;r%leaf_size=2
 call get_command_argument(1,guard)
 select case(trim(guard))
 case('bad_algorithm');c%algorithm='unknown';call c%fit(x,labels);error stop 'algorithm accepted'
 case('bad_leaf');c%leaf_size=0;call c%fit(x,labels);error stop 'leaf accepted'
 case('tree_csr');call c%fit(x,labels);prob=c%predict_proba(csr_from_dense(q));error stop 'tree CSR accepted'
 case('weighted_kd')
  c%metric_params%w=[1._dp,2._dp];call c%fit(x,labels);error stop 'weighted KD accepted'
 end select
 call c%fit(x,labels);call r%fit(x,y)
 call require(c%fit_method_=='kd_tree'.and.r%fit_method_=='kd_tree','radius fitting stores KDTree backend')
 call require(all(c%predict(q)==[-4,5,5]),'KDTree radius classifier predictions')
 prediction=r%predict(q);call require(all(prediction==y([2,7,11])),'KDTree radius regressor predictions')
 call require(all(c%predict()==-4),'tree most frequent outlier probabilities use fitted numeric label')
 g=radius_neighbors_graph(c,0._dp,mode='distance',include_self=.true.)
 call require(size(g%indices)==12.and.all(g%data==0),'functional tree graph includes self')
 g=radius_neighbors_graph(r,0._dp,mode='distance',include_self=.false.)
 call require(size(g%indices)==0,'functional tree graph excludes self')
 c%algorithm='brute';c%leaf_size=99
 call require(c%fit_method_=='kd_tree'.and.all(c%predict(q)==[-4,5,5]),'constructor edits retain fitted radius geometry')
 c%algorithm='auto';call c%fit(x(:2,:),labels(:2))
 call require(c%fit_method_=='kd_tree','radius auto has no K sample-count cutoff')
 settings%items(1)%name='metric';settings%items(1)%value=param(get_metric('manhattan'))
 call set_search_params(c,settings);c%algorithm='ball_tree';call c%fit(x,labels)
 prob=c%predict_proba(q);call require(all([prob(1,1),prob(2,2),prob(3,2)]==1),'radius tree metric-object probabilities')
 params%p=3;params%w=[1._dp,2._dp];r%metric_params=params;r%algorithm='ball_tree';call r%fit(x,y)
 call clone_imputer_estimator(r,fresh)
 select type(fresh)
 type is(radius_neighbors_regressor)
  call require(fresh%algorithm=='ball_tree'.and.fresh%leaf_size==2.and.allocated(fresh%metric_params%w),'radius clone preserves tree and named metric controls')
  call require(.not.allocated(fresh%y_matrix_).and.fresh%fit_method_=='','radius clone resets fitted state')
 end select
 settings%items(1)%name='outlier_label';settings%items(1)%value=param([5]);call set_search_params(c,settings)
 call clone_model(c,fresh)
 select type(fresh)
 type is(radius_neighbors_classifier)
  call require(allocated(fresh%metric_object).and.allocated(fresh%outlier_labels),'radius clone preserves object/outlier constructor controls')
  call require(.not.allocated(fresh%y_matrix_),'radius clone clears targets')
 end select
 c%algorithm='kd_tree';call c%fit(csr_from_dense(x),labels)
 call require(c%fit_method_=='brute','radius CSR fit uses brute fallback')
 settings%items(1)%name='metric';settings%items(1)%value=param('precomputed');call set_search_params(c,settings)
 call require(search_pairwise(c),'radius precomputed input tag')
 settings%items(1)%value=param(get_metric('euclidean'));call set_search_params(c,settings)
 call require(.not.search_pairwise(c),'radius object metric overrides precomputed tag')
 print *,'Radius backends, typed controls, constructor clones and functional graphs: PASS'
end program
