program test_pairwise_dispatch
 use sklearn_common,only:dp,require
 use sklearn_pairwise_distances,only:pairwise_distances,pairwise_distances_csr
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use,intrinsic::ieee_arithmetic
 implicit none
 real(dp),target::x(3,2),y(3,2)
 real(dp),allocatable::d(:,:)
 type(csr_matrix),target::s
 type(csr_matrix)::t
 character(32)::arg
 integer,allocatable::ptr(:),cols(:)
 real(dp),allocatable::data(:)
 integer::i
 x(1,:)=[0._dp,0._dp];x(2,:)=[1._dp,0._dp];x(3,:)=[0._dp,2._dp];y=x
 call get_command_argument(1,arg)
 select case(trim(arg))
 case('vi_shape')
  d=pairwise_distances(x,metric='mahalanobis',vi=reshape([1._dp,2._dp],[2,1]))
  error stop 'invalid VI shape accepted'
 case('csr_precomputed_dense')
  s=csr_from_arrays(2,2,[1,2,3],[1,2],[1._dp,1._dp])
  d=pairwise_distances(s,metric='precomputed')
  error stop 'implicit dense precomputed allocation accepted'
 case('csr_result_metric')
  s=csr_from_arrays(2,2,[1,2,3],[1,2],[1._dp,1._dp])
  t=pairwise_distances_csr(s,metric='euclidean')
  error stop 'non-precomputed CSR return accepted'
 end select
 d=pairwise_distances(x)
 call require(d(1,1)==0.and.d(1,2)==1.and.abs(d(2,3)-sqrt(5._dp))<1.e-14_dp,'self Euclidean dispatch')
 d=pairwise_distances(x,x,metric='cosine')
 call require(d(1,1)==0.and.d(2,2)==0,'aliased cosine diagonal')
 d=pairwise_distances(x,y,metric='cosine')
 call require(d(1,1)==1,'distinct zero rows retain cross cosine distance')
 d=pairwise_distances(x,metric='russellrao')
 call require(d(2,2)==0,'SciPy self diagonal is zero')
 d=pairwise_distances(x,y,metric='russellrao')
 call require(d(2,2)==.5_dp,'SciPy cross diagonal is evaluated')
 d=pairwise_distances(x,metric=negative_zero)
 call require(ieee_is_negative(d(1,1)).and..not.ieee_is_negative(d(1,2)),'Source callable symmetrization zero signs')
 d=pairwise_distances(x,y,metric=negative_zero)
 call require(all(ieee_is_negative(d)),'cross callable zero signs')
 d=pairwise_distances(x,metric='minkowski',p=0._dp)
 call require(.not.ieee_is_finite(d(1,2)).and.d(1,1)==0,'zero Minkowski power')
 d=pairwise_distances(x,metric='minkowski',p=1._dp,w=[2._dp,3._dp])
 call require(d(2,3)==8,'weighted Minkowski')
 d=pairwise_distances(x,metric='seuclidean',v=[1._dp,4._dp])
 call require(abs(d(2,3)-sqrt(2._dp))<1.e-14_dp,'standardized Euclidean')
 s=csr_from_dense(x)
 d=pairwise_distances(s,x,metric='l1')
 call require(d(2,3)==3,'mixed Manhattan alias')
 s=csr_from_arrays(2,1000000000,[1,2,3],[1000000000,1000000000],[0._dp,1._dp])
 d=pairwise_distances(s)
 call require(d(1,2)==1,'billion-feature sparse Euclidean')
 d=pairwise_distances(s,metric='manhattan')
 call require(d(1,2)==1,'billion-feature sparse Manhattan')
 d=pairwise_distances(s,metric='cosine')
 call require(d(1,2)==1.and.d(1,1)==0,'billion-feature sparse cosine')
 s=csr_from_arrays(2,2,[1,3,4],[2,1,1],[1._dp,0._dp,2._dp])
 t=pairwise_distances_csr(s);t%data(1)=3
 call require(s%data(1)==1.and.all(t%indptr==s%indptr),'owned sparse precomputed result')
 if(arg=='--memory')then
  allocate(ptr(1000001),cols(1000000),data(1000000));data=1
  do i=1,1000000
   ptr(i)=i;cols(i)=i
  end do
  ptr(1000001)=1000001
  s=csr_from_arrays(1000000,1000000,ptr,cols,data)
  t=pairwise_distances_csr(s)
  call require(t%n_rows==1000000.and.size(t%data)==1000000,'million-row sparse precomputed result')
  t%data(1)=2
  call require(s%data(1)==1,'million-row result owns data')
  print *,'Sparse precomputed million-row ownership: PASS'
 end if
 print *,'Public distance dispatch, identities, callbacks and billion-feature CSR: PASS'
contains
 function negative_zero(a,b)result(value)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::value
  value=-0._dp
 end function
end program
