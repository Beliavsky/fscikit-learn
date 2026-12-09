program test_hdbscan_csr_features
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:hdbscan
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_pipeline,only:pipeline
 use,intrinsic::ieee_arithmetic
 implicit none
 type(hdbscan)::model,reference
 type(csr_matrix)::sparse,saved,wide
 type(pipeline)::chain
 real(dp)::x(36,3),weights(36),nan,inf
 integer,allocatable::labels(:),again(:)
 integer::i,j,mode
 character(32)::action
 call get_command_argument(1,action)
 do i=1,36
  j=(i-1)/12;x(i,:)=[.04_dp*mod(i,7)+j*3._dp,.05_dp*mod(i,5)+j*2._dp,.03_dp*mod(i,11)+j*4._dp]
 enddo
 sparse=csr_from_dense(x);saved=sparse
 if(action=='metric')then
  model=hdbscan(min_cluster_size=3,metric='minkowski');call model%fit(sparse)
 endif
 if(action=='finite')then
  sparse%data=ieee_value(0._dp,ieee_quiet_nan);call model%fit(sparse)
 endif
 do mode=0,3
  model=hdbscan(min_cluster_size=3,min_samples=3)
  select case(mode)
  case(1);model%store_centers='centroid'
  case(2);model%store_centers='medoid'
  case(3);model%store_centers='both'
  end select
  labels=model%fit_predict(sparse)
  call require(model%n_features_in_==3.and.model%n_clusters_==3,'CSR feature metadata and separated groups')
  call require(all(labels(:12)==labels(1)).and.all(labels(13:24)==labels(13)).and.all(labels(25:)==labels(25)), &
   'CSR separated clusters retain their memberships')
  call require(labels(1)/=labels(13).and.labels(1)/=labels(25).and.labels(13)/=labels(25),'CSR cluster labels are distinct')
  if(mode==1.or.mode==3)call require(all(shape(model%centroids_)==[3,3]),'CSR centroid output shape')
  if(mode==2.or.mode==3)then
   call require(all(shape(model%medoids_)==[3,3]),'CSR medoid output shape')
   do j=1,3
    call require(any([(all(model%medoids_(j,:)==x(i,:)),i=1,36)]),'CSR medoid is an original observation')
   enddo
  endif
  call require(all(sparse%data==saved%data).and.all(sparse%indices==saved%indices).and.all(sparse%indptr==saved%indptr), &
   'CSR fitting preserves caller storage')
  again=model%fit_predict(sparse);call require(all(labels==again),'CSR feature refits are deterministic')
 enddo
 model=hdbscan(min_cluster_size=3,metric='l2');call model%fit(sparse)
 reference=hdbscan(min_cluster_size=3,metric='euclidean');call reference%fit(sparse)
 call require(all(model%labels_==reference%labels_),'CSR Euclidean alias')
 model=hdbscan(min_cluster_size=3,metric='l1');call model%fit(sparse)
 reference=hdbscan(min_cluster_size=3,metric='manhattan');call reference%fit(sparse)
 call require(all(model%labels_==reference%labels_),'CSR Manhattan alias')
 nan=ieee_value(0._dp,ieee_quiet_nan);inf=ieee_value(0._dp,ieee_positive_inf)
 x(2,1)=nan;x(5,2)=inf;x(8,1)=inf;x(8,2)=-inf;sparse=csr_from_dense(x)
 model=hdbscan(min_cluster_size=3);call model%fit(sparse)
 call require(model%labels_(2)==-3.and.model%labels_(5)==-2.and.model%labels_(8)==-3,'CSR nonfinite row labels')
 call require(ieee_is_nan(model%probabilities_(2)).and.model%probabilities_(5)==0,'CSR nonfinite probabilities')
 ! Default fit must not allocate storage proportional to feature width.
 wide=csr_from_arrays(6,200000000,[1,2,3,4,5,6,7],[1,1,1,200000000,200000000,200000000], &
  [1._dp,1.01_dp,1.02_dp,5._dp,5.01_dp,5.02_dp])
 model=hdbscan(min_cluster_size=2,min_samples=2);call model%fit(wide)
 call require(model%n_features_in_==200000000.and.size(model%labels_)==6,'Wide sparse features avoid dense feature storage')
 model=hdbscan(min_cluster_size=3);allocate(chain%steps(1));chain%steps(1)%name='density';allocate(chain%steps(1)%model,source=model)
 labels=chain%fit_predict(saved);reference=hdbscan(min_cluster_size=3);again=reference%fit_predict(saved)
 call require(all(labels==again),'Pipeline delegates CSR feature fitting')
 print '(a)','HDBSCAN CSR feature native passed'
end program
