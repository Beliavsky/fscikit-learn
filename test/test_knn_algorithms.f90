program test_knn_algorithms
 use sklearn_common,only:dp,require
 use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor
 use sklearn_distance_metrics,only:get_metric
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,search_pairwise
 use sklearn_feature_composition,only:clone_model
 use sklearn_imputer_estimators,only:clone_imputer_estimator
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(kneighbors_classifier)::classifier
 type(kneighbors_regressor)::regressor,buffer,alias
 type(neighbor_metric_parameters)::params
 type(parameter_set)::settings
 class(*),allocatable::fresh
 real(dp)::x(12,2),q(3,2),y(12),bx(18,4),bt(18,2),precision(4,4),aq(1,2)
 real(dp),allocatable::prob(:,:),prediction(:),joint(:,:),d(:,:)
 integer,allocatable::ids(:,:)
 integer::labels(12),i
 character(32)::guard
 do i=1,12
  x(i,:)=[real(i,dp),real(i*i,dp)/50];labels(i)=merge(5,-4,i>6);y(i)=2*i
 end do
 q=x([2,7,11],:)
 classifier%n_neighbors=1;regressor%n_neighbors=1
 allocate(settings%items(1));settings%items(1)%name='algorithm';settings%items(1)%value=param('kd_tree')
 call set_search_params(classifier,settings);call set_search_params(regressor,settings)
 classifier%leaf_size=2;regressor%leaf_size=2
 call get_command_argument(1,guard)
 select case(trim(guard))
 case('bad_algorithm');classifier%algorithm='unknown';call classifier%fit(x,labels);error stop 'algorithm accepted'
 case('bad_leaf');classifier%leaf_size=0;call classifier%fit(x,labels);error stop 'leaf accepted'
 case('tree_csr');call classifier%fit(x,labels);prob=classifier%predict_proba(csr_from_dense(q));error stop 'tree CSR accepted'
 case('weighted_kd')
  classifier%metric='minkowski';classifier%metric_params%w=[1._dp,2._dp]
  call classifier%fit(x,labels);error stop 'weighted KD accepted'
 end select
 call classifier%fit(x,labels);call regressor%fit(x,y)
 call require(classifier%search_%fit_method_=='kd_tree'.and.regressor%search_%fit_method_=='kd_tree','KNN exposes fitted KDTree backend')
 call require(all(classifier%predict(q)==[-4,5,5]),'KDTree classifier predictions')
 prediction=regressor%predict(q);call require(all(prediction==y([2,7,11])),'KDTree regressor predictions')
 classifier%algorithm='brute';classifier%leaf_size=99
 call require(classifier%search_%fit_method_=='kd_tree','constructor changes retain fitted backend until refit')
 settings%items(1)%name='metric';settings%items(1)%value=param(get_metric('manhattan'))
 call set_search_params(classifier,settings);classifier%algorithm='ball_tree'
 call classifier%fit(x,labels);prob=classifier%predict_proba(q)
 call require(all([prob(1,1),prob(2,2),prob(3,2)]==1),'tree metric objects support scalar uniform probabilities')
 params%p=3;params%w=[1._dp,2._dp]
 settings%items(1)%name='metric';settings%items(1)%value=param('minkowski');call set_search_params(regressor,settings)
 settings%items(1)%name='metric_params';settings%items(1)%value=param(params);call set_search_params(regressor,settings)
 regressor%algorithm='ball_tree';call regressor%fit(x,y)
 call clone_imputer_estimator(regressor,fresh)
 select type(fresh)
 type is(kneighbors_regressor)
  call require(fresh%algorithm=='ball_tree'.and.fresh%leaf_size==2,'regression clone preserves tree constructor controls')
  call require(allocated(fresh%metric_params%w).and..not.allocated(fresh%y_matrix_),'regression clone preserves named metrics and clears learned state')
 end select
 call clone_model(classifier,fresh)
 select type(fresh)
 type is(kneighbors_classifier)
  call require(allocated(fresh%metric_object).and.fresh%algorithm=='ball_tree','classification clone preserves metric object controls')
  call require(.not.allocated(fresh%y_matrix_).and.fresh%n_samples_fit_==0,'classification clone resets fitted tree and labels')
 end select
 classifier%algorithm='kd_tree';call classifier%fit(csr_from_dense(x),labels)
 call require(classifier%search_%fit_method_=='brute','CSR fitting retains Source brute fallback')
 settings%items(1)%name='metric';settings%items(1)%value=param('precomputed');call set_search_params(classifier,settings)
 call require(search_pairwise(classifier),'KNN precomputed search input tag')
 settings%items(1)%value=param(get_metric('euclidean'));call set_search_params(classifier,settings)
 call require(.not.search_pairwise(classifier),'KNN metric object shadows precomputed constructor name')
 aq(1,:)=[2.1_dp,.09_dp];alias%n_neighbors=2
 alias%metric='infinity';call alias%fit(x(:5,:),y(:5))
 prediction=alias%predict_mutable(csr_from_dense(aq))
 call require(alias%search_%fit_method_=='brute'.and.prediction(1)==5,'auto-fallback Chebyshev alias supports CSR queries')
 alias%metric='p';alias%p=3;call alias%fit(x(:5,:),y(:5))
 prediction=alias%predict_mutable(csr_from_dense(aq))
 call require(prediction(1)==5,'auto-fallback Minkowski alias supports CSR queries')
 ! Sequential implicit CSR Mahalanobis queries retain Source work state.
 bx(1,:)=[1,0,1,1]
 bx(2,:)=[1,0,1,1]
 bx(3,:)=[0,0,0,0]
 bx(4,:)=[1,0,0,0]
 bx(5,:)=[0,1,0,0]
 bx(6,:)=[1,0,1,0]
 bx(7,:)=[0,1,0,1]
 bx(8,:)=[0,0,0,1]
 bx(9,:)=[0,0,1,0]
 bx(10,:)=[1,0,0,1]
 bx(11,:)=[1,1,0,0]
 bx(12,:)=[0,0,0,1]
 bx(13,:)=[1,0,1,0]
 bx(14,:)=[0,1,1,1]
 bx(15,:)=[0,0,1,1]
 bx(16,:)=[0,0,0,0]
 bx(17,:)=[1,1,0,1]
 bx(18,:)=[1,0,1,1]
 do i=1,18;bt(i,:)=[sin(real(i,dp))+.1_dp*(i-1),cos(real(i+1,dp))-.2_dp*(i-1)];end do
 precision=0
 do i=1,4;precision(i,i)=1/(1._dp+.25_dp*i);end do
 precision(1,2)=.02_dp;precision(2,1)=.02_dp
 buffer%algorithm='brute';buffer%n_neighbors=4;buffer%metric_object=get_metric('mahalanobis',vi=precision)
 call buffer%fit(csr_from_dense(bx),bt)
 call buffer%kneighbors_mutable(distances=d,indices=ids)
 joint=buffer%predict_matrix_mutable()
 call require(maxval(abs(joint(1,:)-[.9497654296704303_dp,-1.5276621014656595_dp]))<1.e-13_dp, &
  'sequential implicit CSR KNN prediction retains metric work state')
 print *,'KNN backend selection, typed search controls and constructor-only clones: PASS'
end program
