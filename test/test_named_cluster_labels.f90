program test_named_cluster_labels
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans
 use sklearn_sequential_selection,only:sequential_feature_selector
 implicit none
 type(kmeans)::base
 type(sequential_feature_selector)::selector
 real(dp)::x(36,5),y(36)
 logical,allocatable::mask(:)
 integer::i,j
 do i=1,36
  do j=1,5
   x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp)
  end do
 end do
 y=.125_dp+.5_dp*merge(1._dp,0._dp,x(:,2)>0)+merge(1._dp,0._dp,x(:,4)>0)
 base%n_clusters=4;base%n_init=1;base%random_state=7;base%max_iter=30
 selector%n_features_to_select=2;selector%cv=3;selector%scoring='adjusted_rand_score'
 call selector%fit(x,y,base);mask=selector%get_support()
 call require(all(mask.eqv.[.false.,.true.,.false.,.true.,.false.]),'named clustering scorer lost nonintegral label partitions')
 print *,'named clustering scoring preserves real label partitions'
end program
