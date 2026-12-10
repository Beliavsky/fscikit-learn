program reference_ridge_class_cv_scoring_driver
  use sklearn_common,only:dp
  use sklearn_ridge_classification,only:ridge_classifier_cv
  implicit none
  type(ridge_classifier_cv)::model
  real(dp),allocatable::x(:,:),w(:),cw(:),alphas(:),decision(:,:)
  integer,allocatable::y(:,:),prediction(:,:)
  character(64)::scorer_name
  integer::n,p,q,vector,cv,plans,intercept,weight_mode,class_mode,store,na,nc,ios,i,j,a,b
  do
    read(*,*,iostat=ios)n,p,q,vector,cv,plans,intercept,weight_mode,class_mode,store,na,nc
    if(ios<0)exit
    if(ios/=0)error stop 'bad classifier CV frame'
    read(*,'(a)')scorer_name
    allocate(x(n,p),y(n,q),w(n),cw(nc),alphas(na))
    read(*,*)((x(i,j),j=1,p),i=1,n)
    read(*,*)((y(i,j),j=1,q),i=1,n)
    read(*,*)w
    if(nc>0)read(*,*)cw
    if(na>0)read(*,*)alphas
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
    if(vector/=0)then
      if(class_mode==2)then
        select case(weight_mode)
        case(0);call model%fit(x,y(:,1),class_weight=cw)
        case(1);call model%fit(x,y(:,1),sample_weight=w,class_weight=cw)
        case(2);call model%fit(x,y(:,1),sample_weight=w(1),class_weight=cw)
        end select
      else
        select case(weight_mode)
        case(0);call model%fit(x,y(:,1))
        case(1);call model%fit(x,y(:,1),sample_weight=w)
        case(2);call model%fit(x,y(:,1),sample_weight=w(1))
        end select
      endif
      prediction=reshape(model%predict(x),[n,1])
    else
      if(class_mode==2)then
        select case(weight_mode)
        case(0);call model%fit(x,y,class_weight=cw)
        case(1);call model%fit(x,y,sample_weight=w,class_weight=cw)
        case(2);call model%fit(x,y,sample_weight=w(1),class_weight=cw)
        end select
      else
        select case(weight_mode)
        case(0);call model%fit(x,y)
        case(1);call model%fit(x,y,sample_weight=w)
        case(2);call model%fit(x,y,sample_weight=w(1))
        end select
      endif
      prediction=model%predict_matrix(x)
    endif
    decision=model%decision_function(x)
    write(*,*)size(model%classes_),size(model%coef_,1),model%n_outputs_,merge(1,0,model%multilabel_)
    write(*,*)model%classes_
    write(*,'(*(es26.17e3,1x))')model%alpha_,model%best_score_
    write(*,'(*(es26.17e3,1x))')model%cv_scores_
    write(*,'(*(es26.17e3,1x))')reshape(model%coef_,[size(model%coef_)])
    write(*,'(*(es26.17e3,1x))')model%intercept_
    write(*,'(*(es26.17e3,1x))')reshape(decision,[size(decision)])
    write(*,*)reshape(prediction,[size(prediction)])
    if(vector/=0)then
      write(*,'(*(es26.17e3,1x))')model%score(x,y(:,1)),model%score(x,y(:,1),sample_weight=w)
    else
      write(*,'(*(es26.17e3,1x))')model%score(x,y),model%score(x,y,sample_weight=w)
    endif
    if(allocated(model%cv_results_))then
      write(*,*)shape(model%cv_results_)
      write(*,'(*(es26.17e3,1x))')reshape(model%cv_results_,[size(model%cv_results_)])
    else
      write(*,*)0,0,0
    endif
    deallocate(x,y,w,cw,alphas)
  enddo
end program
