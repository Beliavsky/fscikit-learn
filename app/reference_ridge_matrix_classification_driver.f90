program reference_ridge_matrix_classification_driver
 use sklearn_common,only:dp,require
 use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(ridge_classifier)::model
 type(ridge_classifier_cv)::cv
 real(dp),allocatable::x(:,:),y(:,:),w(:),class_weights(:),cw(:,:),decision(:,:),row(:)
 integer,allocatable::prediction(:,:)
 integer::task,n,p,q,nc,weighted,balanced,explicit,intercept,i,j,k
 real(dp)::score
 read(*,*)task,n,p,q,nc,weighted,balanced,explicit,intercept
 allocate(x(n,p),y(n,q),cw(nc,q))
 do i=1,n
  call bits(row,p);x(i,:)=row
 end do
 do i=1,n
  call bits(row,q);y(i,:)=row
 end do
 call require(all(y==anint(y)),'Ridge classifier targets must be integral')
 if(weighted/=0)call bits(w,n)
 if(explicit/=0)then
  do i=1,nc
   call bits(row,q);cw(i,:)=row
  end do
  class_weights=cw(:,1)
 else
  deallocate(cw)
 end if
 model%alpha=.3_dp;model%fit_intercept=intercept/=0;model%class_weight_balanced=balanced/=0
 cv%fit_intercept=model%fit_intercept;cv%class_weight_balanced=model%class_weight_balanced
 if(task==0)then
  call model%fit(x,int(y),w,class_weights)
 else
  cv%alphas=[.01_dp,.1_dp,1._dp,10._dp];cv%store_cv_results=.true.
  call cv%fit(x,int(y),w,class_weights);model=cv%ridge_classifier
 end if
 decision=model%decision_function(x);prediction=model%predict_matrix(x)
 score=model%score(x,int(y),sample_weight=w)
 write(*,*)size(model%classes_),size(model%coef_,1),merge(1,0,model%multilabel_)
 write(*,*)model%classes_
 do i=1,size(model%coef_,1)
  call numbers(model%coef_(i,:))
 end do
 call numbers(model%intercept_)
 do i=1,n
  call numbers(decision(i,:))
 end do
 do i=1,n
  write(*,*)prediction(i,:)
 end do
 call numbers([score])
 if(task/=0)then
  call numbers([cv%alpha_,cv%best_score_]);call numbers(cv%cv_scores_)
  do k=1,4
   do i=1,n
    call numbers(cv%cv_results_(i,:,k))
   end do
  end do
 end if
contains
 subroutine bits(values,count)
  real(dp),allocatable,intent(out)::values(:)
  integer,intent(in)::count
  integer(int64)::raw(count)
  read(*,*)raw;values=transfer(raw,[(0._dp,j=1,count)])
 end subroutine
 subroutine numbers(values)
  real(dp),intent(in)::values(:)
  write(*,'(*(es26.17e3,1x))')values
 end subroutine
end program
