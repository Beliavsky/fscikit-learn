program test_sparse_multiclass
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier,output_code_classifier
  use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb,gaussian_nb
  use sklearn_sgd,only:sgd_classifier
  use sklearn_linear_model,only:perceptron,passive_aggressive_classifier
  use sklearn_svm,only:linear_svc,svc
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan
  implicit none
  type(csr_matrix)::x,before,wide
  type(multinomial_nb)::mnb
  type(bernoulli_nb)::bnb
  type(complement_nb)::cnb
  type(gaussian_nb)::gnb
  type(sgd_classifier)::sgd
  type(perceptron)::percep
  type(passive_aggressive_classifier)::pa
  type(linear_svc)::margin
  type(svc)::kernel
  type(one_vs_rest_classifier)::constant
  type(output_code_classifier)::constant_code
  real(dp)::dense(18,3),weights(18)
  real(dp),allocatable::prob(:,:)
  integer::y(18),i
  integer,parameter::labels(3)=[-2,5,12]
  integer,allocatable::prediction(:)
  do i=1,18
    dense(i,:)=[real(mod(i,3),dp),real(mod(i,4),dp),real(mod(i,5),dp)]
    y(i)=labels(mod(i,3)+1);weights(i)=real(mod(i,5),dp)/3
  end do
  x=csr_from_dense(dense);before=x
  mnb%alpha=.4_dp;bnb%alpha=.4_dp;cnb%alpha=.4_dp;cnb%norm=.true.
  call check_counts(mnb);call check_counts(bnb);call check_counts(cnb)
  sgd%shuffle=.false.;sgd%max_iter=4;sgd%tol=-1;sgd%learning_rate='constant';sgd%eta0=.02_dp
  percep%shuffle=.false.;percep%max_iter=4;percep%tol=-1
  pa%shuffle=.false.;pa%max_iter=4;pa%tol=-1;pa%average=3
  call check_margin(sgd,.true.);call check_margin(percep,.true.);call check_margin(pa,.true.)
  call check_margin(margin,.false.);call check_margin(kernel,.false.)
  call require(all(x%indptr==before%indptr).and.all(x%indices==before%indices),'sparse wrapper preserves indices')
  call require(all(transfer(x%data,[0_int64])==transfer(before%data,[0_int64])),'sparse wrapper preserves values')
  ! A wide constant problem must not allocate a dense sample-by-feature matrix
  ! or invoke a base estimator that would reject its NaN storage.
  wide=csr_from_arrays(3,100000000,[1,2,2,2],[7],[ieee_value(0._dp,ieee_quiet_nan)])
  call constant%fit(wide,[9,9,9],gnb)
  prediction=constant%predict(wide);prob=constant%predict_proba(wide)
  call require(all(prediction==9).and.all(ieee_is_finite(prob)),'wide sparse NaN constant OVR')
  call constant_code%fit(wide,[9,9,9],gnb)
  prediction=constant_code%predict(wide)
  call require(all(prediction==9),'wide sparse NaN constant output-code')
  print *,'sparse multiclass reductions: PASS'
contains
  subroutine check_counts(base)
    class(multinomial_nb),intent(in)::base
    type(one_vs_rest_classifier)::sparse_model,dense_model,streaming
    type(one_vs_one_classifier)::pairs
    type(output_code_classifier)::code,dense_code
    type(csr_matrix)::first,last
    real(dp),allocatable::a(:,:),b(:,:),responses(:,:)
    real(dp)::distance(3)
    real(dp)::votes(18,3),confidence(18,3)
    class(multinomial_nb),allocatable::reference
    type(csr_matrix)::subset
    integer,allocatable::rows(:),binary(:),predicted(:)
    integer::j,k,ids(18)
    call sparse_model%fit(x,y,base,weights);call dense_model%fit(dense,y,base,weights)
    a=sparse_model%predict_proba(x);b=dense_model%predict_proba(dense)
    call require(maxval(abs(a-b))<1.e-12_dp,'canonical CSR NB OVR probabilities')
    first=csr_from_dense(dense(:6,:));last=csr_from_dense(dense(7:,:))
    call streaming%partial_fit(first,y(:6),base,labels,weights(:6))
    call streaming%partial_fit(last,y(7:),sample_weight=weights(7:))
    b=streaming%predict_proba(x)
    call require(maxval(abs(a-b))<1.e-12_dp,'canonical CSR NB streaming OVR probabilities')
    call pairs%fit(x,y,base,weights)
    a=pairs%decision_function(x);votes=0;confidence=0;ids=[(j,j=1,18)]
    ! Sparse and dense ComplementNB may choose different binary labels at
    ! exact ties, also observed in sklearn. Reconstruct from sparse heads.
    do j=1,3
      do k=j+1,3
        rows=pack(ids,y==labels(j).or.y==labels(k));subset=sparse_rows(x,rows)
        binary=merge(1,0,y(rows)==labels(k))
        allocate(reference,source=base);call reference%fit(subset,binary,weights(rows))
        predicted=reference%predict(x);b=reference%predict_proba(x)
        votes(:,j)=votes(:,j)+merge(1._dp,0._dp,predicted==0)
        votes(:,k)=votes(:,k)+merge(1._dp,0._dp,predicted==1)
        confidence(:,j)=confidence(:,j)-b(:,2);confidence(:,k)=confidence(:,k)+b(:,2)
        deallocate(reference)
      end do
    end do
    b=votes+confidence/(3*(abs(confidence)+1))
    call require(maxval(abs(a-b))<1.e-12_dp,'canonical CSR NB OVO independent sparse heads')
    call code%fit(x,y,base,weights);call dense_code%fit(dense,y,base,weights)
    call require(all(code%code_book_==dense_code%code_book_),'CSR output-code storage-independent random words')
    allocate(responses(18,size(code%estimators_)))
    do j=1,size(responses,2)
      binary=[(int(code%code_book_(findloc(labels,y(k),dim=1),j)),k=1,18)]
      if(all(binary==binary(1)))then
        responses(:,j)=real(binary(1),dp)
      else
        allocate(reference,source=base);call reference%fit(x,binary,weights)
        b=reference%predict_proba(x);responses(:,j)=b(:,2);deallocate(reference)
      end if
    end do
    predicted=code%predict(x)
    do k=1,18
      distance=sum((spread(responses(k,:),1,3)-code%code_book_)**2,dim=2)
      call require(predicted(k)==labels(minloc(distance,dim=1)),'CSR output-code independent sparse heads')
    end do
  end subroutine
  subroutine check_margin(base,incremental)
    class(*),intent(in)::base
    logical,intent(in)::incremental
    type(one_vs_rest_classifier)::ovr
    type(one_vs_one_classifier)::ovo
    type(output_code_classifier)::code
    real(dp),allocatable::response(:,:)
    call ovr%fit(x,y,base);call ovo%fit(x,y,base);call code%fit(x,y,base)
    response=ovr%decision_function(x)
    call require(all(shape(response)==[18,3]).and.all(ieee_is_finite(response)),'CSR margin OVR dispatch')
    response=ovo%decision_function(x)
    call require(all(shape(response)==[18,3]).and.all(ieee_is_finite(response)),'CSR margin OVO dispatch')
    prediction=code%predict(x)
    call require(all([(any(labels==prediction(i)),i=1,size(prediction))]),'CSR margin output-code dispatch')
    if(incremental)then
      ovr=one_vs_rest_classifier();ovo=one_vs_one_classifier()
      call ovr%partial_fit(x,y,base,labels);call ovo%partial_fit(x,y,base,labels)
      response=ovr%decision_function(x)
      call require(all(ieee_is_finite(response)),'CSR incremental margin OVR dispatch')
      response=ovo%decision_function(x)
      call require(all(ieee_is_finite(response)),'CSR incremental margin OVO dispatch')
    end if
  end subroutine
end program
