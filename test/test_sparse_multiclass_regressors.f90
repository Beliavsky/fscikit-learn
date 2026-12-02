program test_sparse_multiclass_regressors
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_linear_model,only:linear_regression,ridge
  use sklearn_sgd,only:sgd_regressor
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier
  implicit none
  type(linear_regression)::ols
  type(ridge)::regularized
  type(sgd_regressor)::stochastic
  type(csr_matrix)::x,before
  real(dp)::dense(18,3),weights(18)
  integer::i,y(18)
  integer,parameter::labels(3)=[-2,5,12]
  do i=1,18
    dense(i,:)=[real(mod(i,3),dp),real(mod(i,4),dp),real(mod(i,5),dp)]
    y(i)=labels(mod(i,3)+1);weights(i)=real(mod(i,5),dp)/3
  end do
  x=csr_from_dense(dense);before=x
  regularized%alpha=.7_dp
  stochastic%max_iter=4;stochastic%tol=-1;stochastic%shuffle=.false.
  stochastic%learning_rate='constant';stochastic%eta0=.02_dp;stochastic%alpha=.001_dp
  stochastic%warm_start=.true.
  call verify(ols,.false.);call verify(regularized,.false.);call verify(stochastic,.true.)
  call require(all(x%indptr==before%indptr).and.all(x%indices==before%indices),'CSR regressor indices preserved')
  call require(all(x%data==before%data),'CSR regressor values preserved')
  print *,'sparse regression multiclass bases: PASS'
contains
  subroutine fit_reference(model,data,target,weight)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::data
    real(dp),intent(in)::target(:)
    real(dp),optional,intent(in)::weight(:)
    call reset_sgd_fit(model)
    select type(model)
    class is(linear_regression)
      call model%fit(data,target)
    type is(sgd_regressor)
      call model%fit(data,target,weight)
    end select
  end subroutine
  function response(model,data)result(values)
    class(*),intent(in)::model
    type(csr_matrix),intent(in)::data
    real(dp),allocatable::values(:)
    select type(model)
    class is(linear_regression)
      values=model%predict(data)
    type is(sgd_regressor)
      values=model%predict(data)
    end select
  end function
  subroutine verify(base,weighted)
    class(*),intent(inout)::base
    logical,intent(in)::weighted
    class(*),allocatable::reference
    type(one_vs_rest_classifier)::ovr
    type(one_vs_one_classifier)::ovo
    type(csr_matrix)::subset
    real(dp)::responses(18,3),votes(18,3),confidence(18,3),target(18),best
    real(dp),allocatable::weight(:),margin(:,:),p(:),published_before(:)
    integer::j,k,row,best_class,expected(18),ids(18)
    integer,allocatable::rows(:),predicted(:)
    if(weighted)weight=weights
    call fit_reference(base,x,real(mod([(j,j=1,18)],2),dp))
    published_before=response(base,x)
    call ovr%fit(x,y,base,weight)
    do j=1,3
      allocate(reference,source=base);target=merge(1._dp,0._dp,y==labels(j))
      call fit_reference(reference,x,target,weight);responses(:,j)=response(reference,x)
      deallocate(reference)
    end do
    do row=1,18
      best=-huge(1._dp);best_class=1
      do j=1,3
        if(responses(row,j)>=best)then
          best=responses(row,j);best_class=j
        end if
      end do
      expected(row)=labels(best_class)
    end do
    predicted=ovr%predict(x)
    call require(all(predicted==expected),'CSR regression OVR independent margins')
    call ovo%fit(x,y,base,weight)
    votes=0;confidence=0;ids=[(j,j=1,18)]
    do j=1,3
      do k=j+1,3
        rows=pack(ids,y==labels(j).or.y==labels(k));subset=sparse_rows(x,rows)
        allocate(reference,source=base)
        target(:size(rows))=merge(1._dp,0._dp,y(rows)==labels(k))
        if(weighted)then
          call fit_reference(reference,subset,target(:size(rows)),weights(rows))
        else
          call fit_reference(reference,subset,target(:size(rows)))
        end if
        p=response(reference,x);deallocate(reference)
        votes(:,j)=votes(:,j)+merge(1._dp,0._dp,p==0)
        votes(:,k)=votes(:,k)+merge(1._dp,0._dp,p==1)
        confidence(:,j)=confidence(:,j)-p;confidence(:,k)=confidence(:,k)+p
      end do
    end do
    margin=ovo%decision_function(x)
    call require(maxval(abs(margin-(votes+confidence/(3*(abs(confidence)+1)))))<1.e-12_dp, &
      'CSR regression OVO independent votes and confidence')
    call require(all(response(base,x)==published_before),'CSR regression fitted prototype preserved')
  end subroutine
end program
