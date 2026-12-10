program reference_ridge_cv_splits_driver
  use sklearn_common,only:dp
  use sklearn_model_selection,only:ridge_cv
  use sklearn_base_dispatch,only:train_regressor
  implicit none
  type(ridge_cv)::model
  real(dp),allocatable::x(:,:),y(:),w(:),alphas(:),pred(:),matrix(:,:)
  character(64)::scorer_name
  integer::n,p,cv,intercept,mode,store,count,plans,nt,nv,ios,i,j
  do
    read(*,*,iostat=ios)n,p,cv,intercept,mode,store,count,plans
    if(ios<0)exit
    if(ios/=0)error stop 'bad RidgeCV frame'
    read(*,'(a)')scorer_name
    allocate(x(n,p),y(n),w(n),alphas(count))
    read(*,*)((x(i,j),j=1,p),i=1,n)
    read(*,*)y
    read(*,*)w
    if(count>0)read(*,*)alphas
    if(allocated(model%splits))deallocate(model%splits)
    if(plans>=0)then
      allocate(model%splits(plans))
      do i=1,plans
        read(*,*)nt,nv
        allocate(model%splits(i)%train(nt),model%splits(i)%test(nv))
        if(nt>0)read(*,*)model%splits(i)%train
        if(nv>0)read(*,*)model%splits(i)%test
      enddo
    endif
    model%cv=cv;model%fit_intercept=intercept/=0;model%alphas=alphas;model%store_cv_results=store/=0
    model%scoring=trim(scorer_name)
    select case(mode)
    case(0)
      call model%fit(x,y)
    case(1)
      call model%fit(x,y,sample_weight=w)
    case(2)
      call model%fit(x,y,sample_weight=w(1))
    case(3)
      call model%fit(x,y,sample_weight=w(:n-1))
    case(4)
      call train_regressor(model,x,y,w)
    case default
      error stop 'bad weight mode'
    end select
    write(*,'(*(es26.17e3,1x))')model%alpha_,model%best_score_,model%intercept_
    write(*,'(*(es26.17e3,1x))')model%coef_
    if(allocated(model%cv_results_))then
      write(*,*)size(model%cv_results_,1),size(model%cv_results_,2)
      write(*,'(*(es26.17e3,1x))')reshape(model%cv_results_,[size(model%cv_results_)])
    else
      write(*,*)0,0
    endif
    write(*,'(*(es26.17e3,1x))')model%cv_scores_
    deallocate(x,y,w,alphas)
  enddo
end program
