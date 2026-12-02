program test_weighted_linear_multiclass
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:linear_regression,ridge,elastic_net
  use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_libsvm_sparse,only:sparse_rows
  implicit none
  type(linear_regression)::ols
  type(ridge)::regularized
  type(elastic_net)::unsupported
  type(one_vs_rest_classifier)::guard
  type(csr_matrix)::x,subset
  real(dp)::dense(18,3),weights(18),target(18)
  integer::i,y(18)
  integer,parameter::labels(3)=[-2,5,12]
  character(32)::mode
  do i=1,18
    dense(i,:)=[real(mod(i,3),dp),real(mod(i,4),dp),real(mod(i,5),dp)]
    y(i)=labels(mod(i,3)+1);weights(i)=.1_dp+real(mod(i,5),dp)/3
  end do
  weights(1)=0;x=csr_from_dense(dense)
  call get_command_argument(1,mode)
  if(trim(mode)=='unsupported')then
    call guard%fit(dense,y,unsupported,weights)
    error stop 'unsupported weighted descendant accepted'
  end if
  regularized%alpha=.7_dp
  call verify(ols);call verify(regularized)
  print *,'weighted dense/CSR linear multiclass bases: PASS'
contains
  subroutine compare_head(head,expected)
    class(*),intent(in)::head
    class(linear_regression),intent(in)::expected
    select type(head)
    class is(linear_regression)
      call require(same_type_as(head,expected),'weighted linear clone retains dynamic type')
      call require(maxval(abs(head%coef_-expected%coef_))<1.e-12_dp,'weighted linear child coefficients')
      call require(abs(head%intercept_-expected%intercept_)<1.e-12_dp,'weighted linear child intercept')
    class default
      error stop 'wrong weighted linear child type'
    end select
  end subroutine
  subroutine verify(base)
    class(linear_regression),intent(inout)::base
    class(linear_regression),allocatable::reference
    type(one_vs_rest_classifier)::dense_ovr,sparse_ovr
    type(one_vs_one_classifier)::dense_ovo,sparse_ovo
    real(dp),allocatable::before(:),published(:)
    integer::j,k,h,ids(18)
    integer,allocatable::rows(:)
    target=real(mod([(j,j=1,18)],2),dp)
    call base%fit(dense,target,weights);before=base%predict(dense)
    call dense_ovr%fit(dense,y,base,weights);call sparse_ovr%fit(x,y,base,weights)
    do j=1,3
      target=merge(1._dp,0._dp,y==labels(j))
      allocate(reference,source=base);call reference%fit(dense,target,weights)
      call compare_head(dense_ovr%estimators_(j)%estimator_,reference);deallocate(reference)
      allocate(reference,source=base);call reference%fit(x,target,weights)
      call compare_head(sparse_ovr%estimators_(j)%estimator_,reference);deallocate(reference)
    end do
    call dense_ovo%fit(dense,y,base,weights);call sparse_ovo%fit(x,y,base,weights)
    ids=[(j,j=1,18)];h=0
    do j=1,3
      do k=j+1,3
        h=h+1;rows=pack(ids,y==labels(j).or.y==labels(k))
        target(:size(rows))=merge(1._dp,0._dp,y(rows)==labels(k))
        allocate(reference,source=base)
        call reference%fit(dense(rows,:),target(:size(rows)),weights(rows))
        call compare_head(dense_ovo%estimators_(h)%estimator_,reference);deallocate(reference)
        allocate(reference,source=base);subset=sparse_rows(x,rows)
        call reference%fit(subset,target(:size(rows)),weights(rows))
        call compare_head(sparse_ovo%estimators_(h)%estimator_,reference);deallocate(reference)
      end do
    end do
    published=base%predict(dense)
    call require(all(published==before),'weighted linear wrappers preserve fitted prototype')
  end subroutine
end program
