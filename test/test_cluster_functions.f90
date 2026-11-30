program test_cluster_functions
 use sklearn_common,only:dp,require
 use sklearn_dbscan,only:dbscan,dbscan_result
 use sklearn_cluster,only:mean_shift,mean_shift_result
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(dbscan)::density
 type(mean_shift)::modes
 type(dbscan_result)::clusters,sparse_clusters
 type(mean_shift_result)::shifts
 type(csr_matrix)::sparse
 real(dp)::x(9,2),distance(9,9),weights(9),original(9,2),seeds(2,2)
 integer::i,j
 x(:,1)=[0._dp,.1_dp,.2_dp,3._dp,3.1_dp,3.2_dp,9._dp,9.1_dp,20._dp]
 x(:,2)=0;original=x;weights=[1._dp,1._dp,1._dp,-1._dp,0._dp,4._dp,1._dp,1._dp,0._dp]
 density%eps=.3_dp;density%min_samples=2;call density%fit(x,weights)
 clusters=dbscan(x,eps=.3_dp,min_samples=2,sample_weight=weights)
 call require(all(clusters%core_sample_indices==density%core_sample_indices_),'functional DBSCAN core indices')
 call require(all(clusters%labels==density%labels_),'functional DBSCAN weighted labels')
 sparse=csr_from_dense(x);sparse_clusters=dbscan(sparse,eps=.3_dp,min_samples=2,sample_weight=weights)
 call require(all(sparse_clusters%labels==clusters%labels),'functional CSR DBSCAN features')
 do i=1,9
  do j=1,9
   distance(i,j)=sqrt(sum((x(i,:)-x(j,:))**2))
  end do
 end do
 sparse=csr_from_dense(distance,store_zeros=.true.)
 sparse_clusters=dbscan(sparse,eps=.3_dp,min_samples=2,metric='precomputed',sample_weight=weights)
 call require(all(sparse_clusters%labels==clusters%labels),'functional CSR DBSCAN explicit zero distances')
 clusters%labels=-99
 call require(all(density%labels_/=-99),'functional DBSCAN result owns arrays')
 density=dbscan();call density%fit(x);clusters=dbscan(x)
 call require(all(clusters%labels==density%labels_),'functional DBSCAN default controls')
 seeds=x([1,4],:);modes%bandwidth=.3_dp;modes%cluster_all=.false.;modes%max_iter=0
 call modes%fit(x,seeds)
 shifts=mean_shift(x,bandwidth=.3_dp,seeds=seeds,cluster_all=.false.,max_iter=0)
 call require(all(shifts%labels==modes%labels_),'functional MeanShift explicit seed controls')
 call require(all(shifts%cluster_centers==modes%cluster_centers_),'functional MeanShift centers')
 shifts%cluster_centers=-99
 call require(all(modes%cluster_centers_/=-99),'functional MeanShift result owns arrays')
 modes=mean_shift();call modes%fit(x);shifts=mean_shift(x)
 call require(all(shifts%labels==modes%labels_),'functional MeanShift automatic bandwidth')
 call require(all(x==original),'clustering functions preserve caller input')
 print *,'DBSCAN and MeanShift functional tests passed'
end program
