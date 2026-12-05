program test_sparse_model_selection
 use sklearn_common,only:dp,require
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:linear_regression
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(select_from_model)::m,copied
 type(linear_regression)::base
 type(csc_matrix)::x,back,big
 type(csr_matrix)::rows,z
 type(feature_string)::names(4)
 type(feature_string),allocatable::out(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 real(dp),allocatable::expected(:,:)
 integer::i
 x=csc_from_arrays(3,4,[1,3,4,6,7],[3,1,2,3,3,1],[2._dp,0._dp,7._dp,1._dp,-1._dp,9._dp])
 rows=csr_from_csc(x);base%coef_=[4._dp,0._dp,-2._dp,0._dp]
 do i=1,4;names(i)%text='f'//achar(48+i);end do
 m%prefit=.true.;z=m%fit_transform(x,base,names)
 call require(z%n_cols==2.and.z%nnz()==4,'sparse model selector retains duplicates and explicit zeros')
 out=m%get_feature_names_out();call require(out(1)%text=='f1'.and.out(2)%text=='f3','sparse model feature names')
 back=m%inverse_transform(z);expected=x%to_dense();expected(:,2)=0;expected(:,4)=0
 call require(all(back%to_dense()==expected),'sparse model inverse zero fill')
 copied=m
 block
  type(select_from_model)::direct
  direct%prefit=.true.;direct%max_features=100;allocate(direct%estimator,source=base)
  z=direct%transform(rows);call require(z%n_cols==2,'oversized direct prefit cap selects available features')
 end block
 base%coef_=0;m%numeric_threshold=10;m%threshold='value'
 z=m%transform(rows);call require(z%n_cols==0.and.z%nnz()==0,'no-selection sparse output adapter')
 z=copied%transform(rows);call require(z%n_cols==2,'prefit clone and copied selector independent')
 copied%max_features_csr_func=>cap;call copied%fit(rows)
 call require(copied%max_features_==1,'sparse callback cap saved')
 z=copied%transform(rows);call require(z%n_cols==1,'sparse callback cap applied')
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.)
 call ieee_set_flag(ieee_underflow,.true.);call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=copied%transform(rows);back=copied%inverse_transform(z)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'sparse model IEEE state preserved')
 call ieee_set_status(status)
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 deallocate(base%coef_);allocate(base%coef_(100000));base%coef_=0;base%coef_(100000)=1
 m=select_from_model();m%prefit=.true.;z=m%fit_transform(big,base);back=m%inverse_transform(z)
 call require(z%n_cols==1.and.back%n_cols==100000.and.back%nnz()==1,'large sparse model selection lifecycle')
 print *,'Sparse model selection: prefit, projections, copies, callbacks, names, IEEE and large lifecycle: PASS'
contains
 integer function cap(a)result(k)
  type(csr_matrix),intent(in)::a
  k=a%n_cols/4
 end function
end program
