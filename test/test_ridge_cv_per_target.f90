program test_ridge_cv_per_target
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  implicit none
  type(ridge_cv)::model,column
  real(dp)::x(18,2),y(18,2),w(18)
  real(dp),allocatable::pred(:,:),scalar(:)
  integer::i,k
  do i=1,18
    x(i,:)=[real(i,dp)/6,sin(real(i,dp))]
    y(i,:)=[2*x(i,1)-x(i,2),5*cos(2*real(i,dp))];w(i)=.5_dp+real(i,dp)/18
  enddo
  model%select_alpha_per_target=.true.;model%store_cv_results=.true.
  model%alphas=[.01_dp,.1_dp,1._dp,100._dp]
  call model%fit(x,y,w);pred=model%predict_matrix(x)
  call require(size(model%alphas_selected_)==2.and.size(model%best_scores_)==2,'selected target vectors')
  call require(all(shape(model%cv_scores_per_target_)==[2,4]),'per-target candidate score axes')
  call require(model%alphas_selected_(1)/=model%alphas_selected_(2),'targets choose distinct penalties')
  column%alphas=model%alphas
  do k=1,2
    call column%fit(x,y(:,k),w);scalar=column%predict(x)
    call require(column%alpha_==model%alphas_selected_(k),'independent selection matches scalar target')
    call require(abs(column%best_score_-model%best_scores_(k))<1.e-12_dp,'target score')
    call require(maxval(abs(pred(:,k)-scalar))<1.e-9_dp,'target prediction uses selected penalty')
  enddo
  model%scoring='r2';call model%fit(x,y,w)
  call require(size(model%alphas_selected_)==2,'named per-target matrix scorer')
  model%select_alpha_per_target=.false.;call model%fit(x,y,w)
  call require(.not.allocated(model%alphas_selected_).and..not.allocated(model%best_scores_), &
    'shared selection clears per-target learned fields')
  model%scoring='auto';model%select_alpha_per_target=.true.
  call model%fit(x,y(:,1),w)
  call require(size(model%alphas_selected_)==1.and.model%alpha_==model%alphas_selected_(1),'vector per-target auto convention')
  print *,'RidgeCV independent target penalties, scores, predictions and refit native passed'
end program
