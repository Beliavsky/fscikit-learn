program test_sparse_univariate
 use sklearn_common,only:dp,require
 use sklearn_univariate_selection
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc,csc_from_csr
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(select_percentile)::percentile
 type(select_fpr)::fpr
 type(select_fdr)::fdr
 type(select_fwe)::fwe
 type(generic_univariate_select)::generic
 type(csc_matrix)::x,big,back
 type(csr_matrix)::z
 type(feature_string)::input_names(4)
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::scores(:),dense(:,:)
 integer::j
 logical,allocatable::mask(:)
 x=csc_from_arrays(3,4,[1,4,6,8,9],[3,1,1,2,1,3,2,1,2], &
  [7._dp,0._dp,2._dp,5._dp,9._dp,-0._dp,4._dp,8._dp,99._dp])
 do j=1,4;input_names(j)%text=achar(96+j);end do
 percentile%percentile=50;generic%mode='k_best';generic%param=2
 call check(percentile);call check(fpr);call check(fdr);call check(fwe);call check(generic)
 call generic%fit_scores([1._dp,2._dp,3._dp,4._dp],feature_names=input_names)
 names=generic%get_feature_names_out(input_names)
 call require(names(1)%text=='c'.and.names(2)%text=='d','supplied feature names match fitted names')
 call generic%fit_scores([1._dp,2._dp,3._dp,4._dp]);names=generic%get_feature_names_out()
 call require(.not.allocated(generic%feature_names_in_).and.names(1)%text=='x2','refit clears old names')
 generic%param=0;z=generic%transform(x);dense=generic%inverse_transform(reshape([real(dp)::],[3,0]))
 call require(z%n_cols==0.and.all(dense==0),'empty CSR projection and retained dense empty inverse adapter')
 generic%mode='percentile';generic%param=50
 call generic%fit_scores([-ieee_value(0._dp,ieee_positive_inf),ieee_value(0._dp,ieee_quiet_nan), &
  ieee_value(0._dp,ieee_positive_inf),1._dp])
 mask=generic%get_support()
 call require(all(mask.eqv.[.false.,.false.,.true.,.true.]),'percentile uses rounded finite endpoint difference')
 generic%mode='k_best'
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1),scores(100000))
 big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 scores=0;scores(100000)=1;generic%param=1;call generic%fit_scores(scores)
 z=generic%transform(big);back=generic%inverse_transform(z)
 call require(z%n_cols==1.and.size(z%data)==1.and.back%n_cols==100000.and.size(back%data)==1, &
  'large sparse selector lifecycle never densifies')
 print *,'Sparse univariate projection, inverse, names, IEEE and large lifecycle: PASS'
contains
 subroutine check(model)
  class(generic_univariate_select),intent(inout)::model
  type(csr_matrix)::rows,z
  type(csc_matrix)::restored
  type(feature_string),allocatable::names(:)
  real(dp),allocatable::want(:,:),got(:,:),full(:,:)
  logical,allocatable::mask(:)
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  call model%fit_scores([1._dp,4._dp,4._dp,0._dp],[.01_dp,.02_dp,.04_dp,.2_dp],input_names)
  z=model%transform(x);restored=model%inverse_transform(z);names=model%get_feature_names_out()
  mask=model%get_support();rows=csr_from_csc(x);z=model%transform(rows);restored=model%inverse_transform(csc_from_csr(z))
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'univariate selectors preserve IEEE state')
  call ieee_set_status(status)
  full=x%to_dense();got=z%to_dense();want=full(:,model%get_support_indices())
  call require(all(got==want),'CSR/CSC selected values match dense projection')
  full(:,pack([(j,j=1,4)],.not.mask))=0;got=restored%to_dense()
  call require(all(got==full),'sparse inverse restores dropped columns as zero')
  call require(size(names)==count(mask).and.size(x%data)==9,'names follow mask and input buffers remain intact')
 end subroutine
end program
