program reference_ridge_classifier_solver_driver
  use sklearn_common,only:dp
  use sklearn_ridge_classification,only:ridge_classifier
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  implicit none
  type(ridge_classifier)::model
  type(csr_matrix)::csr
  type(csc_matrix)::csc
  real(dp),allocatable::x(:,:),w(:),decision(:,:)
  integer,allocatable::y(:,:),prediction(:,:)
  integer::n,p,q,storage,intercept,balanced,positive,maxiter,seed,i,j,ios
  character(16)::solver
  real(dp)::alpha,tol
  do
    read(*,*,iostat=ios)n,p,q,storage,intercept,balanced,positive,maxiter,seed,alpha,tol
    if(ios<0)exit
    if(ios/=0)error stop 'bad classifier solver frame'
    read(*,'(a)')solver
    allocate(x(n,p),w(n),y(n,q))
    read(*,*)((x(i,j),j=1,p),i=1,n)
    read(*,*)((y(i,j),j=1,q),i=1,n)
    read(*,*)w
    model=ridge_classifier();model%alpha=alpha;model%tol=tol;model%solver=solver
    model%max_iter=maxiter;model%random_state=seed;model%positive=positive/=0
    model%fit_intercept=intercept/=0;model%class_weight_balanced=balanced/=0
    csr=csr_from_dense(x);csc=csc_from_csr(csr)
    select case(storage)
    case(0)
      call model%fit(x,y,w);decision=model%decision_function(x);prediction=model%predict_matrix(x)
    case(1)
      call model%fit(csr,y,w);decision=model%decision_function(csr);prediction=model%predict_matrix(csr)
    case(2)
      call model%fit(csc,y,w);decision=model%decision_function(csc);prediction=model%predict_matrix(csc)
    end select
    write(*,*)model%solver_
    write(*,*)size(model%classes_),size(model%coef_,1)
    write(*,*)model%classes_
    write(*,*)model%n_iter_
    write(*,'(*(es26.17e3,1x))')reshape(model%coef_,[size(model%coef_)]),model%intercept_
    write(*,'(*(es26.17e3,1x))')reshape(decision,[size(decision)])
    write(*,*)reshape(prediction,[size(prediction)])
    deallocate(x,w,y)
  enddo
end program
