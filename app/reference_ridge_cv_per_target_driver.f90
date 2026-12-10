program reference_ridge_cv_per_target_driver
  use sklearn_common,only:dp
  use sklearn_model_selection,only:ridge_cv
  use sklearn_base_dispatch,only:train_regressor
  implicit none
  type(ridge_cv)::model
  real(dp),allocatable::x(:,:),y(:,:),w(:),alphas(:),pred(:),matrix(:,:)
  character(64)::scorer_name
  integer::n,p,targets,cv,intercept,mode,store,independent,count,ios,i,j
  do
    read(*,*,iostat=ios)n,p,targets,cv,intercept,mode,store,independent,count
    if(ios<0)exit
    if(ios/=0)error stop 'bad RidgeCV frame'
    read(*,'(a)')scorer_name
    allocate(x(n,p),y(n,targets),w(n),alphas(count))
    read(*,*)((x(i,j),j=1,p),i=1,n)
    read(*,*)((y(i,j),j=1,targets),i=1,n)
    read(*,*)w
    if(count>0)read(*,*)alphas
    model%cv=cv;model%fit_intercept=intercept/=0;model%alphas=alphas;model%store_cv_results=store/=0;model%select_alpha_per_target=independent/=0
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
      call model%fit(x,y,w)
    case default
      error stop 'bad weight mode'
    end select
    write(*,'(*(es26.17e3,1x))')model%alpha_,model%best_score_
    write(*,'(*(es26.17e3,1x))')model%intercepts_
    write(*,'(*(es26.17e3,1x))')reshape(model%coef_matrix_,[targets*p])
    matrix=model%predict_matrix(x)
    write(*,'(*(es26.17e3,1x))')reshape(matrix,[n*targets])
    if(allocated(model%cv_results_multi_))then
      write(*,*)shape(model%cv_results_multi_)
      write(*,'(*(es26.17e3,1x))')reshape(model%cv_results_multi_,[size(model%cv_results_multi_)])
    else
      write(*,*)0,0,0
    endif
    write(*,'(*(es26.17e3,1x))')model%cv_scores_
    if(allocated(model%alphas_selected_))then
      write(*,*)size(model%alphas_selected_)
      write(*,'(*(es26.17e3,1x))')model%alphas_selected_
      write(*,'(*(es26.17e3,1x))')model%best_scores_
      write(*,'(*(es26.17e3,1x))')reshape(model%cv_scores_per_target_,[size(model%cv_scores_per_target_)])
    else
      write(*,*)0
    endif
    deallocate(x,y,w,alphas)
  enddo
end program
