program reference_ridge_class_cv_sparse_driver
  use sklearn_common,only:dp
  use sklearn_ridge_classification,only:ridge_classifier_cv
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_csc,only:csc_matrix,csc_from_csr
  implicit none
  type(ridge_classifier_cv)::model
  real(dp),allocatable::x(:,:),w(:),cw(:),alphas(:),decision(:,:)
  integer,allocatable::y(:,:),prediction(:,:)
  type(csr_matrix)::xcsr
  type(csc_matrix)::xcsc
  real(dp)::fitted(2)
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::data(:)
  character(64)::scorer_name
  integer::n,p,q,vector,cv,plans,intercept,weight_mode,class_mode,store,na,nc,ios,i,j,a,b,storage,k
  do
    read(*,*,iostat=ios)n,p,q,vector,cv,plans,intercept,weight_mode,class_mode,store,na,nc,storage
    if(ios<0)exit
    if(ios/=0)error stop 'bad classifier CV frame'
    read(*,'(a)')scorer_name
    allocate(x(n,p),y(n,q),w(n),cw(nc),alphas(na))
    read(*,*)((x(i,j),j=1,p),i=1,n)
    read(*,*)((y(i,j),j=1,q),i=1,n)
    read(*,*)w
    if(nc>0)read(*,*)cw
    if(na>0)read(*,*)alphas
    xcsr=csr_from_dense(x)
    if(storage>=2)then
      allocate(ptr(n+1),cols(2*n*p),data(2*n*p));k=1;ptr(1)=1
      do i=1,n
        do j=p,1,-1
          cols(k:k+1)=j;data(k:k+1)=[.25_dp*x(i,j),.75_dp*x(i,j)];k=k+2
        enddo
        ptr(i+1)=k
      enddo
      xcsr=csr_from_arrays(n,p,ptr,cols,data);deallocate(ptr,cols,data)
    endif
    xcsc=csc_from_csr(xcsr)
    if(store>=0)model=ridge_classifier_cv()
    if(allocated(model%splits))deallocate(model%splits)
    model%cv=cv;model%fit_intercept=intercept/=0
    model%class_weight_balanced=class_mode==1;model%store_cv_results=store>0;model%alphas=alphas;model%scoring=trim(scorer_name)
    if(plans/=0)then
      allocate(model%splits(max(0,plans)))
      do i=1,plans
        read(*,*)a,b
        allocate(model%splits(i)%train(a),model%splits(i)%test(b))
        if(a>0)read(*,*)model%splits(i)%train
        if(b>0)read(*,*)model%splits(i)%test
      enddo
    endif
    if(mod(storage,2)==0)then
    if(vector/=0)then
      if(class_mode==2)then
        select case(weight_mode)
        case(0);call model%fit(xcsr,y(:,1),class_weight=cw)
        case(1);call model%fit(xcsr,y(:,1),sample_weight=w,class_weight=cw)
        case(2);call model%fit(xcsr,y(:,1),sample_weight=w(1),class_weight=cw)
        end select
      else
        select case(weight_mode)
        case(0);call model%fit(xcsr,y(:,1))
        case(1);call model%fit(xcsr,y(:,1),sample_weight=w)
        case(2);call model%fit(xcsr,y(:,1),sample_weight=w(1))
        end select
      endif
      prediction=reshape(model%predict(xcsr),[n,1])
    else
      if(class_mode==2)then
        select case(weight_mode)
        case(0);call model%fit(xcsr,y,class_weight=cw)
        case(1);call model%fit(xcsr,y,sample_weight=w,class_weight=cw)
        case(2);call model%fit(xcsr,y,sample_weight=w(1),class_weight=cw)
        end select
      else
        select case(weight_mode)
        case(0);call model%fit(xcsr,y)
        case(1);call model%fit(xcsr,y,sample_weight=w)
        case(2);call model%fit(xcsr,y,sample_weight=w(1))
        end select
      endif
      prediction=model%predict_matrix(xcsr)
    endif
    decision=model%decision_function(xcsr)
    if(vector/=0)then
      fitted=[model%score(xcsr,y(:,1)),model%score(xcsr,y(:,1),sample_weight=w)]
    else
      fitted=[model%score(xcsr,y),model%score(xcsr,y,sample_weight=w)]
    endif
    else
    if(vector/=0)then
      if(class_mode==2)then
        select case(weight_mode)
        case(0);call model%fit(xcsc,y(:,1),class_weight=cw)
        case(1);call model%fit(xcsc,y(:,1),sample_weight=w,class_weight=cw)
        case(2);call model%fit(xcsc,y(:,1),sample_weight=w(1),class_weight=cw)
        end select
      else
        select case(weight_mode)
        case(0);call model%fit(xcsc,y(:,1))
        case(1);call model%fit(xcsc,y(:,1),sample_weight=w)
        case(2);call model%fit(xcsc,y(:,1),sample_weight=w(1))
        end select
      endif
      prediction=reshape(model%predict(xcsc),[n,1])
    else
      if(class_mode==2)then
        select case(weight_mode)
        case(0);call model%fit(xcsc,y,class_weight=cw)
        case(1);call model%fit(xcsc,y,sample_weight=w,class_weight=cw)
        case(2);call model%fit(xcsc,y,sample_weight=w(1),class_weight=cw)
        end select
      else
        select case(weight_mode)
        case(0);call model%fit(xcsc,y)
        case(1);call model%fit(xcsc,y,sample_weight=w)
        case(2);call model%fit(xcsc,y,sample_weight=w(1))
        end select
      endif
      prediction=model%predict_matrix(xcsc)
    endif
    decision=model%decision_function(xcsc)
    if(vector/=0)then
      fitted=[model%score(xcsc,y(:,1)),model%score(xcsc,y(:,1),sample_weight=w)]
    else
      fitted=[model%score(xcsc,y),model%score(xcsc,y,sample_weight=w)]
    endif
    endif
    write(*,*)size(model%classes_),size(model%coef_,1),model%n_outputs_,merge(1,0,model%multilabel_)
    write(*,*)model%classes_
    write(*,'(*(es26.17e3,1x))')model%alpha_,model%best_score_
    write(*,'(*(es26.17e3,1x))')model%cv_scores_
    write(*,'(*(es26.17e3,1x))')reshape(model%coef_,[size(model%coef_)])
    write(*,'(*(es26.17e3,1x))')model%intercept_
    write(*,'(*(es26.17e3,1x))')reshape(decision,[size(decision)])
    write(*,*)reshape(prediction,[size(prediction)])
    write(*,'(*(es26.17e3,1x))')fitted
    if(allocated(model%cv_results_))then
      write(*,*)shape(model%cv_results_)
      write(*,'(*(es26.17e3,1x))')reshape(model%cv_results_,[size(model%cv_results_)])
    else
      write(*,*)0,0,0
    endif
    deallocate(x,y,w,cw,alphas)
  enddo
end program
