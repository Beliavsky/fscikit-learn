program test_neighbor_graph_metrics
 use sklearn,only:dp,kneighbors_transformer,radius_neighbors_transformer,csr_matrix,csr_from_dense,nearest_neighbors
 use sklearn_common,only:require
 use sklearn_distance_metrics,only:get_metric
 implicit none
 type(kneighbors_transformer)::kn,copy,empty_kn
 type(radius_neighbors_transformer)::rn
 type(nearest_neighbors)::nn
 type(csr_matrix)::g,s
 real(dp)::x(5,2),q(1,2),v(2,2)
 character(32)::guard
 x(:,1)=[0._dp,1._dp,3._dp,7._dp,11._dp];x(:,2)=[0._dp,2._dp,1._dp,4._dp,2._dp]
 q(1,:)=[.25_dp,.5_dp]
 call get_command_argument(1,guard)
 if(guard=='mutated_precomputed')then
  v=reshape([0._dp,1._dp,1._dp,0._dp],[2,2]);s=csr_from_dense(v,.true.)
  kn%metric='precomputed';kn%n_neighbors=1;kn%mode='connectivity';call kn%fit(s)
  kn%metric='invalid';g=kn%transform();stop 1
 else if(guard=='weighted_kd')then
  kn%metric_params%w=[1._dp,2._dp];kn%algorithm='kd_tree';call kn%fit(x);stop 1
 else if(guard=='missing_variance')then
  kn%metric='seuclidean';kn%algorithm='brute';kn%n_neighbors=1;call kn%fit(x)
  print *,'Fit accepted before deferred variance validation'
  g=kn%transform(q);stop 1
 end if
 kn%n_neighbors=1;kn%algorithm='brute';kn%metric_params%w=[1._dp,4._dp]
 g=kn%fit_transform(x)
 call require(g%nnz()==10.and.count(g%data==0)==5,'weighted graphs retain diagonal and k+1')
 g=kn%transform(q)
 call require(all(g%indices==[1,3]),'weighted Minkowski selected support')
 call require(abs(g%data(1)-sqrt(1.0625_dp))<1e-13_dp,'weighted Minkowski first distance')
 call require(abs(g%data(2)-sqrt(8.5625_dp))<1e-13_dp,'weighted Minkowski second distance')
 copy=kn;kn%metric_params%w=[99._dp,99._dp];kn%p=-1;kn%metric='invalid';kn%algorithm='invalid'
 g=kn%transform(q)
 call require(abs(g%data(1)-sqrt(1.0625_dp))<1e-13_dp,'fitted parameters own snapshots')
 g=copy%transform();call require(all(g%data>0),'implicit weighted graphs remove self')
 rn%metric='seuclidean';rn%metric_params%v=[1._dp,4._dp];rn%radius=2;rn%algorithm='brute'
 call rn%fit(x);g=rn%transform(q)
 call require(all(g%indices==[1,2]).and.abs(g%data(1)-sqrt(.125_dp))<1e-13_dp, &
  'standardized Euclidean radius distances')
 s=csr_from_dense(q);g=rn%transform(s)
 call require(all(g%indices==[1,2]),'named standardized Euclidean CSR queries')
 rn%metric_params%v=[77._dp,77._dp];g=rn%transform(q)
 call require(abs(g%data(1)-sqrt(.125_dp))<1e-13_dp,'variance snapshots survive mutation')
 v=0;v(1,1)=1;v(2,2)=.25_dp
 rn%metric='mahalanobis';deallocate(rn%metric_params%v);rn%metric_params%vi=v
 call rn%fit(x);g=rn%transform(q)
 call require(all(g%indices==[1,2]).and.abs(g%data(1)-sqrt(.125_dp))<1e-13_dp, &
  'Mahalanobis precision graph distances')
 rn%metric_object=get_metric('manhattan');rn%algorithm='ball_tree';call rn%fit(x)
 g=rn%transform(q);call require(g%nnz()==1.and.abs(g%data(1)-.75_dp)<1e-13_dp,'metric-object graph')
 rn%metric_object=get_metric('euclidean');rn%algorithm='auto';call rn%fit(x(:3,:))
 call require(rn%fit_method_=='brute','object auto dispatch remains brute')
 deallocate(rn%metric_object,rn%metric_params%vi);rn%metric='euclidean';call rn%fit(x(:3,:))
 call require(rn%fit_method_=='kd_tree','radius auto dispatch does not use a fictitious k')
 kn=empty_kn;kn%n_neighbors=1;call kn%fit(x(:3,:))
 call require(kn%fit_method_=='brute','odd sample auto threshold uses pinned integer half')
 nn%n_neighbors=1;call nn%fit(x(:3,:))
 call require(nn%fit_method_=='brute','shared nearest-neighbor integer-half dispatch')
 copy=empty_kn;copy%n_neighbors=1;copy%algorithm='brute';copy%p=3
 call copy%fit(x);s=csr_from_dense(q);g=copy%transform(s)
 call require(all(g%indices==[1,2]),'constructor-only Minkowski supports dense-fit CSR queries')
 call require(abs(g%data(1)-(.140625_dp)**(1._dp/3))<1e-13_dp,'CSR Minkowski power distance')
 copy%metric='sqeuclidean';call copy%fit(x);g=copy%transform(s)
 call require(all(g%indices==[1,2]).and.maxval(abs(g%data-[.3125_dp,2.8125_dp]))<1e-13_dp, &
  'squared Euclidean CSR K graph retains squared distances')
 rn%metric='sqeuclidean';rn%algorithm='brute';rn%radius=2;call rn%fit(x);g=rn%transform(s)
 call require(g%nnz()==1.and.abs(g%data(1)-.3125_dp)<1e-13_dp,'squared Euclidean radius cutoff is already squared')
 print *,'Neighbor graph metrics, snapshots and dispatch: PASS'
end program
