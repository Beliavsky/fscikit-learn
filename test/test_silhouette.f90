program test_silhouette
 use sklearn_common,only:dp,require
 use sklearn_silhouette,only:silhouette_samples,silhouette_score
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp)::x(4,1),expected(4),v,d(4,4)
 real(dp),allocatable::s(:),again(:)
 integer::labels(4),column(4,1),i,j
 integer(int64)::large_labels(4)
 type(feature_string)::text(4)
 type(csr_matrix)::sparse
 integer,allocatable::ptr(:),many_labels(:)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 character(32)::mode
 call get_command_argument(1,mode)
 x(:,1)=[0._dp,1._dp,3._dp,4._dp];labels=[0,0,1,1];column(:,1)=labels
 expected=[5._dp/7,.6_dp,.6_dp,5._dp/7]
 do i=1,4
  do j=1,4
   d(i,j)=abs(x(i,1)-x(j,1))
  end do
 end do
 if(mode=='precomputed_diagonal')then
  d(1,1)=1.e-8_dp;s=silhouette_samples(d,labels,metric='precomputed');error stop 'nonzero diagonal accepted'
 else if(mode=='vi_shape')then
  s=silhouette_samples(x,labels,metric='mahalanobis',vi=reshape([1._dp,2._dp],[1,2]))
  error stop 'invalid precision shape accepted'
 end if
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 s=silhouette_samples(x,labels)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'silhouette preserves IEEE state')
 call require(maxval(abs(s-expected))<1.e-14_dp,'analytic dense silhouette')
 again=silhouette_samples(x,column,working_memory=0._dp)
 call require(maxval(abs(again-s))<1.e-14_dp,'column labels and row chunks')
 v=silhouette_score(x,labels,sample_size=4,random_state=4294967295_int64)
 call require(abs(v-sum(expected)/4)<1.e-14_dp,'uint32 sampling and score mean')
 large_labels=[huge(1_int64),huge(1_int64),-huge(1_int64),-huge(1_int64)]
 again=silhouette_samples(x,large_labels)
 call require(all(again==s),'int64 label grouping does not lose precision')
 text(1)%text='a';text(2)%text='a ';text(3)%text='b';text(4)%text='b'
 again=silhouette_samples(x,text)
 call require(maxval(abs(again-[0._dp,0._dp,.5_dp,2._dp/3]))<1.e-14_dp,'variable-length string labels')
 sparse=csr_from_arrays(4,1000000000,[1,2,3,4,5],[1000000000,1000000000,1000000000,1000000000],x(:,1))
 again=silhouette_samples(sparse,labels,working_memory=0._dp)
 call require(maxval(abs(again-s))<1.e-14_dp,'billion-feature sparse silhouettes without densification')
 again=silhouette_samples(d,labels,metric='precomputed')
 call require(maxval(abs(again-s))<1.e-14_dp,'precomputed silhouettes')
 again=silhouette_samples(x,labels,metric=negative_diagonal)
 call require(all(again==huge(1._dp)),'Source nonfinite silhouette sanitization')
 v=silhouette_score(x,labels,metric=negative_diagonal)
 call require(.not.ieee_is_finite(v).and.v>0,'score retains overflow in the mean')
 if(mode=='--memory')then
  allocate(ptr(1000001),many_labels(1000000));ptr=1;many_labels=0;many_labels(500001:)=1
  sparse=csr_from_arrays(1000000,1000000,ptr,[integer::],[real(dp)::])
  again=silhouette_samples(sparse,many_labels,metric='precomputed',working_memory=0._dp)
  call require(size(again)==1000000.and.all(again==0),'million-row sparse precomputed reduction')
  print *,'Million-row precomputed silhouette, eight-terabyte dense matrix avoided: PASS'
 end if
 print *,'Silhouettes, typed labels, CSR, callbacks, sampling and IEEE state: PASS'
contains
 function negative_diagonal(a,b)result(value)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::value
  value=0;if(all(a==b))value=-1
 end function
end program
