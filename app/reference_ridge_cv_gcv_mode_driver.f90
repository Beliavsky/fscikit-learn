program reference_ridge_cv_gcv_mode_driver
  use sklearn_common,only:dp
  use sklearn_model_selection,only:ridge_cv
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  implicit none
  type(ridge_cv)::model
  type(csc_matrix)::columns
  type(csr_matrix)::rows
  real(dp),allocatable::x(:,:),y(:,:),w(:),alphas(:),pred(:),matrix(:,:)
  character(64)::scorer_name
  character(8)::gcv_mode
  real(dp)::score_values(2)
  integer::n,p,targets,cv,intercept,mode,store,independent,count,ios,i,j,vector,plan,cut,storage
  do
    read(*,*,iostat=ios)n,p,targets,cv,intercept,mode,store,independent,count,vector,plan,storage
    if(ios<0)exit
    if(ios/=0)error stop 'bad RidgeCV frame'
    read(*,'(a)')scorer_name
    read(*,'(a)')gcv_mode
    allocate(x(n,p),y(n,targets),w(n),alphas(count))
    read(*,*)((x(i,j),j=1,p),i=1,n)
    read(*,*)((y(i,j),j=1,targets),i=1,n)
    read(*,*)w
    if(count>0)read(*,*)alphas
    model=ridge_cv()
    columns=csc_from_dense(x);rows=csr_from_dense(x)
    if(allocated(model%splits))deallocate(model%splits)
    if(plan/=0)then
      cut=n/2;allocate(model%splits(2))
      model%splits(1)%train=[(i,i=1,cut)];model%splits(1)%test=[(i,i=cut+1,n)]
      model%splits(2)%train=[(i,i=cut+1,n)];model%splits(2)%test=[(i,i=1,cut)]
    endif
    model%cv=cv;model%fit_intercept=intercept/=0;model%alphas=alphas;model%store_cv_results=store/=0;model%select_alpha_per_target=independent/=0
    model%scoring=trim(scorer_name);model%gcv_mode=gcv_mode
    select case(storage)
    case(0)
    if(vector/=0)then
    select case(mode)
    case(0)
      call model%fit(x,y(:,1))
    case(1)
      call model%fit(x,y(:,1),sample_weight=w)
    case(2)
      call model%fit(x,y(:,1),sample_weight=w(1))
    case(3)
      call model%fit(x,y(:,1),sample_weight=w(:n-1))
    case(4)
      call model%fit(x,y(:,1),w)
    case default
      error stop 'bad weight mode'
    end select
    else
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
    endif
    if(vector/=0)then
      score_values=[model%score(x,y(:,1)),model%score(x,y(:,1),sample_weight=w)]
    else
      score_values=[model%score(x,y),model%score(x,y,sample_weight=w)]
    endif
    matrix=model%predict_matrix(x)
    case(1)
    if(vector/=0)then
    select case(mode)
    case(0)
      call model%fit(rows,y(:,1))
    case(1)
      call model%fit(rows,y(:,1),sample_weight=w)
    case(2)
      call model%fit(rows,y(:,1),sample_weight=w(1))
    case(3)
      call model%fit(rows,y(:,1),sample_weight=w(:n-1))
    case(4)
      call model%fit(rows,y(:,1),w)
    case default
      error stop 'bad weight mode'
    end select
    else
    select case(mode)
    case(0)
      call model%fit(rows,y)
    case(1)
      call model%fit(rows,y,sample_weight=w)
    case(2)
      call model%fit(rows,y,sample_weight=w(1))
    case(3)
      call model%fit(rows,y,sample_weight=w(:n-1))
    case(4)
      call model%fit(rows,y,w)
    case default
      error stop 'bad weight mode'
    end select
    endif
    if(vector/=0)then
      score_values=[model%score(rows,y(:,1)),model%score(rows,y(:,1),sample_weight=w)]
    else
      score_values=[model%score(rows,y),model%score(rows,y,sample_weight=w)]
    endif
    matrix=model%predict_matrix(rows)
    case(2)
    if(vector/=0)then
    select case(mode)
    case(0)
      call model%fit(columns,y(:,1))
    case(1)
      call model%fit(columns,y(:,1),sample_weight=w)
    case(2)
      call model%fit(columns,y(:,1),sample_weight=w(1))
    case(3)
      call model%fit(columns,y(:,1),sample_weight=w(:n-1))
    case(4)
      call model%fit(columns,y(:,1),w)
    case default
      error stop 'bad weight mode'
    end select
    else
    select case(mode)
    case(0)
      call model%fit(columns,y)
    case(1)
      call model%fit(columns,y,sample_weight=w)
    case(2)
      call model%fit(columns,y,sample_weight=w(1))
    case(3)
      call model%fit(columns,y,sample_weight=w(:n-1))
    case(4)
      call model%fit(columns,y,w)
    case default
      error stop 'bad weight mode'
    end select
    endif
    if(vector/=0)then
      score_values=[model%score(columns,y(:,1)),model%score(columns,y(:,1),sample_weight=w)]
    else
      score_values=[model%score(columns,y),model%score(columns,y,sample_weight=w)]
    endif
    matrix=model%predict_matrix(columns)
    case default
      error stop "invalid storage"
    end select
    write(*,'(*(es26.17e3,1x))')model%alpha_,model%best_score_
    write(*,'(*(es26.17e3,1x))')model%intercepts_
    write(*,'(*(es26.17e3,1x))')reshape(model%coef_matrix_,[targets*p])
    write(*,'(*(es26.17e3,1x))')reshape(matrix,[n*targets])
    if(allocated(model%cv_results_multi_))then
      write(*,*)shape(model%cv_results_multi_)
      write(*,'(*(es26.17e3,1x))')reshape(model%cv_results_multi_,[size(model%cv_results_multi_)])
    else if(allocated(model%cv_results_))then
      write(*,*)size(model%cv_results_,1),1,size(model%cv_results_,2)
      write(*,'(*(es26.17e3,1x))')reshape(model%cv_results_,[size(model%cv_results_)])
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
    write(*,'(*(es26.17e3,1x))')score_values
    deallocate(x,y,w,alphas)
  enddo
end program
