program test_neighbor_metric_parameters
 use sklearn_common,only:dp,require
 use sklearn_neighbors,only:nearest_neighbors,kneighbors_classifier,kneighbors_regressor,neighbor_metric_parameters, &
  radius_neighbors_classifier,radius_neighbors_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan
 implicit none
 type(nearest_neighbors)::nn,empty
 type(kneighbors_classifier)::kc
 type(kneighbors_regressor)::kr
 type(radius_neighbors_classifier)::rc,rc_empty
 type(radius_neighbors_regressor)::rr,rr_empty
 type(neighbor_metric_parameters)::parameters,filtered
 type(csr_matrix)::sparse,graph,reference_graph
 real(dp)::x(9,3),q(2,3),far(1,3),power,precision(3,3)
 real(dp),allocatable::d(:,:),saved(:,:),prediction(:),probability(:,:)
 integer,allocatable::ids(:,:),labels(:)
 integer::i,j
 character(32)::guard,name
 do i=1,9;x(i,:)=[.2_dp*i,real(mod(i,4),dp),.1_dp*i*i];end do
 q=x(:2,:);precision=0
 precision(1,1)=1;precision(2,2)=.5_dp;precision(3,3)=.25_dp
 kc%algorithm='brute';kr%algorithm='brute';rc%algorithm='brute';rr%algorithm='brute'
 call get_command_argument(1,guard)
 if(guard=='weighted_kd')then
  nn%algorithm='kd_tree';nn%metric_params%w=[1._dp,2._dp,3._dp]
  call nn%fit(x);error stop 'weighted named KD metric accepted'
 else if(guard=='missing_variance')then
  nn%algorithm='brute';nn%metric='seuclidean';call nn%fit(x)
  print *,'Named parameter fit accepted before deferred query'
  call nn%kneighbors(q,d,ids);error stop 'missing variance query accepted'
 else if(guard=='mahalanobis_csr')then
  nn%algorithm='brute';nn%metric='mahalanobis';nn%metric_params%vi=precision
  call nn%fit(x);sparse=csr_from_dense(q);call nn%kneighbors(sparse,d,ids)
  error stop 'named Mahalanobis sparse query accepted'
 end if
 parameters%p=1
 call parameters%resolve('minkowski',3._dp,name,power,filtered)
 call require(name=='manhattan'.and.power==1.and..not.filtered%configured(),'named p override canonicalization')
 parameters%w=[1._dp,2._dp,3._dp]
 call parameters%resolve('minkowski',3._dp,name,power,filtered)
 call require(name=='minkowski'.and.power==1.and.allocated(filtered%w),'weights prevent named p reduction')
 nn%n_neighbors=2;nn%metric_params%p=3;nn%metric_params%w=[1._dp,.5_dp,2._dp]
 call nn%fit(x);call nn%kneighbors(q,d,ids);saved=d
 call require(nn%fit_method_=='ball_tree'.and.all(ids(:,1)==[1,2]),'weighted named auto chooses BallTree')
 nn%metric_params%w=[2._dp,3._dp,4._dp];call nn%kneighbors(q,d,ids)
 call require(all(d==saved),'named metric fit owns parameters')
 nn=empty;nn%metric='seuclidean';nn%algorithm='brute';nn%n_neighbors=2
 nn%metric_params%v=[1._dp,2._dp,4._dp];call nn%fit(x)
 call nn%kneighbors(q,d,ids);saved=d;sparse=csr_from_dense(q)
 call nn%kneighbors(sparse,d,ids)
 call require(all(d==saved),'named variance dense/CSR K queries')
 graph=nn%radius_neighbors_graph(sparse,radius=0._dp,mode='distance')
 call require(graph%nnz()==2.and.all(graph%data==0),'named variance brute CSR radius queries')
 kc%metric='seuclidean';kc%metric_params=nn%metric_params;kc%n_neighbors=2
 call kc%fit(x,[(2,i=1,9)]);labels=kc%predict(q);probability=kc%predict_proba(q)
 call require(all(labels==2).and.all(probability==1),'named variance scalar uniform classification')
 kr%metric='minkowski';kr%p=3;kr%metric_params%p=1;kr%n_neighbors=2
 call kr%fit(x,[(2._dp,i=1,9)]);prediction=kr%predict(q)
 call require(all(prediction==2),'named p override K regression')
 nn=empty;nn%metric='mahalanobis';nn%algorithm='brute';nn%n_neighbors=2
 nn%metric_params%vi=precision;call nn%fit(x);call nn%kneighbors(q,d,ids)
 call require(all(ids(:,1)==[1,2]).and.all(d(:,1)==0),'named precision K queries')
 nn%metric_params=neighbor_metric_parameters();call nn%fit(x)
 call nn%kneighbors(distances=d,indices=ids)
 call require(all(ieee_is_finite(d)),'implicit named Mahalanobis estimates precision')
 do i=1,9
  call require(all(ids(i,:)/=i),'implicit named Mahalanobis excludes self')
 end do
 rc%metric='seuclidean';rc%metric_params%v=[1._dp,2._dp,4._dp]
 rc%radius=2;rc%outlier_mode='most_frequent';call rc%fit(x,[(2,i=1,9)])
 labels=rc%predict_mutable(q);call require(all(labels==2),'named variance radius classification')
 far=100;probability=rc%predict_proba_mutable(far)
 call require(all(probability==0),'named variance ClassMode retains literal outlier behavior')
 rr%metric='seuclidean';rr%metric_params=rc%metric_params;rr%radius=2
 call rr%fit(x,[(2._dp,i=1,9)]);prediction=rr%predict(q)
 call require(all(prediction==2),'named variance radius regression')
 sparse=csr_from_dense(x);call kr%fit(sparse,[(3._dp,i=1,9)]);prediction=kr%predict(q)
 call require(all(prediction==3),'sparse K fit uses overridden named p')
 kc%metric='minkowski';kc%p=1;kc%metric_params=neighbor_metric_parameters();kc%metric_params%p=3
 call kc%fit(x,[(mod(i,2),i=1,9)])
 probability=kc%predict_proba_mutable(q)
 call require(kc%metric_params%p==1,'mutable class probability retains Source dictionary p update')
 call kc%fit(x,[(mod(i,2),i=1,9)])
 call kc%kneighbors(q,d,ids)
 call require(all(d(:,1)==0),'refit accepts mutated named parameters')
 do i=1,2
  rc=rc_empty;rc%algorithm='brute';rc%metric='minkowski';rc%p=3;rc%metric_params%p=real(i,dp)
  rr=rr_empty;rr%algorithm='brute';rr%metric='minkowski';rr%p=3;rr%metric_params%p=real(i,dp)
  call rc%fit(x,[(2,j=1,9)]);call rr%fit(x,[(2._dp,j=1,9)])
  sparse=csr_from_dense(q)
  reference_graph=rc%radius_neighbors_graph(q,radius=2._dp,mode='distance')
  graph=rc%radius_neighbors_graph(sparse,radius=2._dp,mode='distance')
  call require(graph%nnz()==reference_graph%nnz(),'canonical named p classifier CSR radius size')
  call require(all(graph%indices==reference_graph%indices).and.all(graph%indptr==reference_graph%indptr).and. &
   all(graph%data==reference_graph%data),'canonical named p classifier CSR radius results')
  reference_graph=rr%radius_neighbors_graph(q,radius=2._dp,mode='distance')
  graph=rr%radius_neighbors_graph(sparse,radius=2._dp,mode='distance')
  call require(graph%nnz()==reference_graph%nnz(),'canonical named p regressor CSR radius size')
  call require(all(graph%indices==reference_graph%indices).and.all(graph%indptr==reference_graph%indptr).and. &
   all(graph%data==reference_graph%data),'canonical named p regressor CSR radius results')
 end do
 nn=empty;nn%algorithm='brute';nn%n_neighbors=2
 nn%metric_params%p=ieee_value(0._dp,ieee_quiet_nan)
 call nn%fit(x);call nn%kneighbors(q,d,ids)
 call require(all(ids(:,1)==0).and.all(ids(:,2)==1),'named NaN power preserves missing heap sentinel')
 kr%metric='minkowski';kr%p=2;kr%n_neighbors=2;kr%weights='uniform'
 kr%metric_params=neighbor_metric_parameters();kr%metric_params%p=ieee_value(0._dp,ieee_quiet_nan)
 call kr%fit(x,[(real(i,dp),i=1,9)]);prediction=kr%predict(q)
 call require(all(prediction==5),'named missing neighbors wrap to the last target as in NumPy')
 nn=empty;nn%metric='seuclidean';nn%algorithm='brute';call nn%fit(x)
 print *,'Named metric parameter storage, snapshots, dispatch and K/radius routes PASS'
end program
